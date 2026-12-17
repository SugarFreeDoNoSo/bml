using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

#if BMLX_SSD
[assembly: AssemblyTitle("Qwen 4 · Banco BMLX")]
#else
[assembly: AssemblyTitle("Qwen 4 · BMLX")]
#endif
[assembly: AssemblyDescription("Chat local de Qwen 4 en el ThinkPad")]
[assembly: AssemblyVersion("1.0.0.0")]

internal static class Program {
#if BMLX_SSD
    internal const string Title="Qwen 4 · Banco BMLX", Motor="MotorBanco.exe", Variant="_Banco";
#else
    internal const string Title="Qwen 4 · BMLX", Motor="MotorBMLX.exe", Variant="";
#endif
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr awareness);
    [STAThread]
    static int Main(){
        SetProcessDpiAwarenessContext(new IntPtr(-4));
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        bool first;
#if DEMO_TEST
        const string mutexName=@"Local\BMLX_Qwen4_Thinkpad_TEST";
#else
        const string mutexName=@"Local\BMLX_Qwen4_Thinkpad";
#endif
        using(var mutex=new Mutex(true,mutexName+Variant,out first)){
            if(!first){
                MessageBox.Show("La demo ya está abierta. Selecciónala en la barra de tareas.",Title);
                return 0;
            }
            using(var form=new ChatWindow()){Application.Run(form);}
            GC.KeepAlive(mutex);
        }
        return Environment.ExitCode;
    }
}

// The Windows job only contains this demo's child. The OS reclaims the
// model mappings even if the UI process exits unexpectedly.
internal sealed class WorkerJob : IDisposable {
    [StructLayout(LayoutKind.Sequential)]
    struct BasicLimits {
        public long PerProcessUserTimeLimit,PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize,MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass,SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct ExtendedLimits {
        public BasicLimits Basic;
        public ulong ReadOperations,WriteOperations,OtherOperations,BytesRead,BytesWritten,OtherBytes;
        public UIntPtr ProcessMemoryLimit,JobMemoryLimit,PeakProcessMemoryUsed,PeakJobMemoryUsed;
    }
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr sa,string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr h,int type,ref ExtendedLimits v,uint len);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr h,IntPtr process);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    IntPtr job;
    public WorkerJob(){
        job=CreateJobObject(IntPtr.Zero,null);
        var limits=new ExtendedLimits();
        limits.Basic.LimitFlags=0x2000;
        if(job!=IntPtr.Zero && !SetInformationJobObject(job,9,ref limits,(uint)Marshal.SizeOf(limits)))Dispose();
    }
    public void Attach(Process p){
        if(job!=IntPtr.Zero)AssignProcessToJobObject(job,p.Handle);
    }
    public void Dispose(){if(job!=IntPtr.Zero){CloseHandle(job);job=IntPtr.Zero;}}
}

internal sealed partial class ChatWindow : Form {
    readonly string home=AppDomain.CurrentDomain.BaseDirectory;
    readonly WebView2 view=new WebView2();
    readonly WorkerJob job=new WorkerJob();
    readonly JavaScriptSerializer json=new JavaScriptSerializer{MaxJsonLength=1100000};
    readonly System.Windows.Forms.Timer timer=new System.Windows.Forms.Timer();
    readonly Stopwatch activity=new Stopwatch();
    Process worker;
    bool busy,closing,loaded;
    CoreWebView2 ui;
#if DEMO_TEST
    readonly int IdleSeconds=Array.IndexOf(Environment.GetCommandLineArgs(),"--tiempo-real")>=0?120:6;
    protected override bool ShowWithoutActivation { get {return true;} }
#else
    const int IdleSeconds=120;
#endif
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr w,int attribute,ref int value,int size);
    public ChatWindow(){
        Text=Program.Title;
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor=Color.FromArgb(16,18,19);
        StartPosition=FormStartPosition.CenterScreen;
        AutoScaleMode=AutoScaleMode.None;
        using(var g=CreateGraphics()){
            double scale=g.DpiX/96.0;
            var screen=Screen.FromControl(this).WorkingArea;
            MinimumSize=new Size((int)Math.Min(screen.Width,560*scale),(int)Math.Min(screen.Height,510*scale));
            Size=new Size((int)Math.Min(1230*scale,screen.Width*0.95),(int)Math.Min(840*scale,screen.Height*0.94));
        }
        int dark=1;
        DwmSetWindowAttribute(Handle,20,ref dark,4);
#if DEMO_TEST
        ShowInTaskbar=false;
        StartPosition=FormStartPosition.Manual;
        Location=new Point(-12000,-12000);
        ClientSize=new Size(1200,780);
#endif
        view.DefaultBackgroundColor=BackColor;
        view.Dock=DockStyle.Fill;
        view.AllowExternalDrop=false;
        Controls.Add(view);
        timer.Interval=1000;
        timer.Tick+=delegate {
            if(!busy && loaded && activity.Elapsed.TotalSeconds>=IdleSeconds)Release("idle");
            if(busy && activity.Elapsed.TotalSeconds>120){
                Release("timeout");
                Notify(new{ @event="error",message="El motor no responde. Inténtalo con una pregunta más corta." });
            }
        };
        Shown+=async delegate {await Initialize();};
        FormClosing+=delegate {closing=true;timer.Stop();StopWorker();job.Dispose();};
        FormClosed+=delegate {timer.Dispose();view.Dispose();};
    }
    static string Resource(string name){
        using(var reader=new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream(name),Encoding.UTF8))
            return reader.ReadToEnd();
    }
    async Task Initialize(){
        try {
            var profile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"BMLX","Qwen4View");
#if DEMO_TEST
            profile=Path.Combine(Path.GetTempPath(),"BMLX-Qwen4-ViewTests");
#endif
            var env=await CoreWebView2Environment.CreateAsync(null,profile+Program.Variant,
                        new CoreWebView2EnvironmentOptions{Language="es-CL"});
            var options=env.CreateCoreWebView2ControllerOptions();
            options.IsInPrivateModeEnabled=true;
            await view.EnsureCoreWebView2Async(env,options);
            if(closing)return;
            ui=view.CoreWebView2;
            ui.Settings.AreBrowserAcceleratorKeysEnabled=false;
            ui.Settings.AreDefaultContextMenusEnabled=false;
            ui.Settings.AreDevToolsEnabled=false;
            ui.Settings.IsStatusBarEnabled=false;
            ui.Settings.IsGeneralAutofillEnabled=false;
            ui.Settings.IsPasswordAutosaveEnabled=false;
            ui.Settings.IsSwipeNavigationEnabled=false;
            ui.Settings.IsZoomControlEnabled=false;
            ui.NewWindowRequested+=delegate(object sender,CoreWebView2NewWindowRequestedEventArgs args){args.Handled=true;};
            bool firstDocument=true;
            ui.NavigationStarting+=delegate(object sender,CoreWebView2NavigationStartingEventArgs args){
#if DEMO_TEST
                Checkpoint("Local UI navigation "+args.Uri.Substring(0,Math.Min(38,args.Uri.Length)));
#endif
                // NavigateToString starts with a data URI and obtains an about:blank origin.
                if(!firstDocument || (args.Uri!="about:blank" &&
                   !args.Uri.StartsWith("data:text/html",StringComparison.OrdinalIgnoreCase)))args.Cancel=true;
                firstDocument=false;
            };
            ui.WebMessageReceived+=FromPage;
            ui.ProcessFailed+=delegate(object sender,CoreWebView2ProcessFailedEventArgs args){
                if(args.ProcessFailedKind==CoreWebView2ProcessFailedKind.BrowserProcessExited ||
                   args.ProcessFailedKind==CoreWebView2ProcessFailedKind.RenderProcessExited)
                    Fatal("La vista del chat se cerró. Vuelve a abrir la aplicación.");
            };
            timer.Start();
            string css=Resource("ui.css"),script=Resource("ui.js");
#if BMLX_SSD
            css+="\n"+Resource("bank.css");
            script+="\nconst bankResults=JSON.parse("+json.Serialize(Resource("medianas.json"))+");\n"+Resource("bank.js");
#endif
            string page=Resource("ui.html").Replace("/* STYLES */",css).Replace("/* SCRIPT */",script);
#if DEMO_TEST
            testDir=Path.Combine(home,"pruebas");
            ui.NavigationCompleted+=delegate(object sender,CoreWebView2NavigationCompletedEventArgs args){
                Checkpoint("Loaded="+args.IsSuccess+" "+args.WebErrorStatus);
            };
#endif
            ui.NavigateToString(page);
#if DEMO_TEST
            await RunChecks();
#endif
        }catch(Exception ex){if(!closing)Fatal("No se pudo iniciar la demo de Qwen 4.\n"+ex.Message);}
    }
    void Fatal(string message){
        if(closing)return;
        StopWorker();
#if DEMO_TEST
        File.WriteAllText(Path.Combine(home,"pruebas","fallo.txt"),message);
        Environment.ExitCode=1;
#else
        MessageBox.Show(this,message,Text,MessageBoxButtons.OK,MessageBoxIcon.Error);
#endif
        Close();
    }
    void Notify(object data){if(!closing && ui!=null)ui.PostWebMessageAsJson(json.Serialize(data));}
    void StartWorker(){
        if(worker!=null && !worker.HasExited)return;
        StopWorker();
        var info=new ProcessStartInfo {
            FileName=Path.Combine(home,Program.Motor),
            WorkingDirectory=Directory.GetParent(home.TrimEnd('\\')).FullName,
            RedirectStandardOutput=true,RedirectStandardError=true,RedirectStandardInput=true,
            UseShellExecute=false, CreateNoWindow=true,StandardOutputEncoding=new UTF8Encoding(false)
        };
        var p=new Process { StartInfo=info };
        p.Start();
        worker=p;
        job.Attach(p);
        p.BeginErrorReadLine();
        ReadWorker(p);
    }
    async void ReadWorker(Process p){
        try {
            for(;;){
                string line=await p.StandardOutput.ReadLineAsync();
                if(closing || p!=worker)return;
                if(line==null)break;
                var data=json.Deserialize<Dictionary<string,object>>(line);
                string kind=(string)data["event"];
                activity.Restart();
                if(kind=="loaded")loaded=true;
                if(kind=="done")busy=false;
                if(kind=="error"){
                    busy=false;
                    StopWorker();
                    ui.PostWebMessageAsJson(line);
                    return;
                }
                ui.PostWebMessageAsJson(line);
            }
        }catch(Exception){if(closing || p!=worker)return;}
        if(!closing && p==worker){
            StopWorker();
            busy=false;
            Notify(new{ @event="error",message="Se cerró el motor. Comprueba la memoria disponible y vuelve a intentarlo." });
        }
    }
    void StopWorker(){
        var p=worker;worker=null;loaded=false;
        if(p==null)return;
        // Kill is asynchronous. A new turn can arrive immediately after
        // "released", while Windows is still unmapping several GiB.
        try{
            if(!p.HasExited){p.Kill();p.WaitForExit(1500);}
        }catch(InvalidOperationException){}
        catch(System.ComponentModel.Win32Exception){}
        finally{p.Dispose();}
    }
    void Release(string why){
        StopWorker();busy=false;
        Notify(new{ @event="released",reason=why });
    }
    async void FromPage(object sender,CoreWebView2WebMessageReceivedEventArgs args){
#if DEMO_TEST
        Checkpoint("IPC "+args.Source.Substring(0,Math.Min(30,args.Source.Length)));
#endif
        if(closing || args.Source!="about:blank")return;
        Process dest=null;
        try {
            var input=json.Deserialize<Dictionary<string,object>>(args.WebMessageAsJson);
            string op=(string)input["op"];
            if(op=="hello"){
#if BMLX_SSD
                // The results view works even when the model is offline.
                if(!busy)Notify(new{ @event="ready" });
#else
                if(!busy)StartWorker();
#endif
                return;
            }
            if(op=="copy"){
                string text=(string)input["text"];
                try{if(!String.IsNullOrEmpty(text))Clipboard.SetText(text);Notify(new{@event="copied"});}
                catch(ExternalException){Notify(new{@event="copyError"});}
                return;
            }
            if(op=="stop" || op=="reset" || op=="release"){Release(op);return;}
            if(op!="generate" || busy)return;
            StartWorker();
            dest=worker;busy=true;activity.Restart();
            // Direct anonymous pipes: no shell, socket, request log or external API.
            var payload=new UTF8Encoding(false).GetBytes(json.Serialize(input)+"\n");
            Stream pipe=dest.StandardInput.BaseStream;
            await pipe.WriteAsync(payload,0,payload.Length);await pipe.FlushAsync();
        }catch(Exception){
            if(closing || (dest!=null && dest!=worker))return;
            StopWorker();busy=false;
            Notify(new{ @event="error",message="No se pudo abrir el motor local. Comprueba "+Program.Motor+" y la carpeta model." });
        }
    }
}
