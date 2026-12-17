#pragma once
#include "paint.hpp"

namespace q4::ui {
constexpr UINT Update=WM_APP+14;
enum Id { NewChat=101,Release,Send,Length,Example1,Example2,Example3,Input,History };
constexpr const wchar_t *examples[]={
    L"¿Qué hace la caché L1?",
    L"Sugiere una ruta por Chile",
    L"Escribe código en Python"
};
constexpr const wchar_t *prompts[]={
    L"Explica en tres frases qué hace la caché L1 de un procesador.",
    L"Sugiere una ruta de tres días por el sur de Chile, con un lugar destacado por día.",
    L"Escribe una función breve en Python que cuente cuántas veces aparece cada palabra de un texto."
};
struct Notice {
    Progress current;
    string piece,error;
    bool finished=false,stopped=false,limited=false;
};

struct Window {
    HWND root=nullptr,input=nullptr,history=nullptr;
    HWND send=nullptr,release=nullptr,length=nullptr,newchat=nullptr,example[3]{};
    Style style;
    Brush editorBrush{field};
    Session session;
    vector<string> messages;
    std::atomic<bool> cancel{false};
    std::thread task;
    Progress progress;
    U maximum,context;
    L bytes=0,blocks=0;
    bool running=false,closing=false,empty=true,focused=false,resident=false;
    double lastUse=0;
    wstring phase=L"Listo",foot;
    int w=0,h=0,split=0,left=0,cw=0,bottom=0,mid=0;
    explicit Window(const Options &o):session(o.folder),maximum(o.maximum),context(o.context){}
    ~Window(){cancel=true;if(task.joinable())task.join();}
    HWND element(const wchar_t *type,int id,const wchar_t *label,DWORD flags){
        HWND item=CreateWindowExW(0,type,label,WS_VISIBLE|WS_CHILD|WS_TABSTOP|flags,0,0,0,0,root,
                  HMENU(INT_PTR(id)),GetModuleHandleW(nullptr),nullptr);
        check(item!=nullptr,"No se pudo crear un control de la ventana.");
        return item;
    }
    static LRESULT CALLBACK editProc(HWND hwnd,UINT msg,WPARAM wp,LPARAM lp,UINT_PTR,DWORD_PTR data){
        auto &app=*reinterpret_cast<Window*>(data);
        if(msg==WM_KEYDOWN && wp==VK_RETURN && !(GetKeyState(VK_SHIFT)&0x8000)){
            if(!app.running)PostMessageW(app.root,WM_COMMAND,Send,0);
            return 0;
        }
        if(msg==WM_CHAR && wp==VK_RETURN && !(GetKeyState(VK_SHIFT)&0x8000))return 0;
        if(msg==WM_KEYDOWN && wp=='A' && (GetKeyState(VK_CONTROL)&0x8000)){
            SendMessageW(hwnd,EM_SETSEL,0,-1);return 0;
        }
        if((msg==WM_PAINT || msg==WM_PRINTCLIENT) && !GetWindowTextLengthW(hwnd)){
            auto result=DefSubclassProc(hwnd,msg,wp,lp);
            HDC dc=wp?HDC(wp):GetDC(hwnd);
            RECT r{};GetClientRect(hwnd,&r);r.left+=app.style.px(3);r.bottom=app.style.px(22);
            app.style.text(dc,app.running?L"Generando respuesta…":L"Escribe una pregunta…",r,Style::Body,dim);
            if(!wp)ReleaseDC(hwnd,dc);
            return result;
        }
        return DefSubclassProc(hwnd,msg,wp,lp);
    }
    void create(){
        newchat=element(L"BUTTON",NewChat,L"+   Nuevo chat",BS_OWNERDRAW);
        history=element(MSFTEDIT_CLASS,History,L"",ES_MULTILINE|ES_READONLY|ES_AUTOVSCROLL|WS_VSCROLL|ES_NOHIDESEL);
        SetWindowTextW(history,L"");
        SendMessageW(history,EM_EXLIMITTEXT,0,1<<24);
        SendMessageW(history,EM_SETBKGNDCOLOR,0,bg);
        SendMessageW(history,EM_SETEDITSTYLE,SES_EXTENDBACKCOLOR,SES_EXTENDBACKCOLOR);
        SetWindowTheme(history,L"DarkMode_Explorer",nullptr);
        ShowWindow(history,SW_HIDE);
        for(U i=0;i<3;++i)example[i]=element(L"BUTTON",Example1+i,examples[i],BS_OWNERDRAW);
        input=element(L"EDIT",Input,L"",ES_MULTILINE|ES_AUTOVSCROLL|ES_WANTRETURN);
        SendMessageW(input,EM_SETLIMITTEXT,24000,0);
        SetWindowSubclass(input,editProc,1,DWORD_PTR(this));
        length=element(L"BUTTON",Length,L"",BS_OWNERDRAW);
        send=element(L"BUTTON",Send,L"Enviar",BS_OWNERDRAW);
        release=element(L"BUTTON",Release,L"Liberar RAM",BS_OWNERDRAW);
        font(GetDpiForWindow(root));
        update();
        SetTimer(root,1,1000,nullptr);
        SetFocus(input);
    }
    void font(UINT dpi){
        style.reset(dpi);
        setFont(input,style.fonts[Style::Body]);
        setFont(history,style.fonts[Style::Body]);
        for(HWND h:{newchat,length,send,release,example[0],example[1],example[2]})
            setFont(h,style.fonts[Style::Bold]);
        layout();
    }
    void update(){
        SetWindowTextW(send,running?L"Detener":L"Enviar");
        SetWindowTextW(length,(std::to_wstring(maximum)+L" tokens  ▾").c_str());
        EnableWindow(send,running || GetWindowTextLengthW(input)>0);
        EnableWindow(release,!running && resident);
        EnableWindow(length,!running);EnableWindow(newchat,!running);
        SendMessageW(input,EM_SETREADONLY,running,0);
        for(HWND item:example)ShowWindow(item,empty?SW_SHOW:SW_HIDE);
        ShowWindow(history,empty?SW_HIDE:SW_SHOW);
        InvalidateRect(input,nullptr,TRUE);
        InvalidateRect(root,nullptr,FALSE);
    }
    void layout(){
        RECT r{};GetClientRect(root,&r);
        w=style.units(r.right);h=style.units(r.bottom);
        if(!w||!h||!input)return;
        const bool compact=w<990;
        left=compact?26:38;
        split=w-(compact?238:278);cw=split-2*left;
        bottom=h-156;
        mid=80+std::max(10,(bottom-80-291)/2);
        move(newchat,style.box(split-left-124,21,124,36));
        move(history,style.box(left,96,cw,bottom-115));
        const int ew=std::min(cw,476);
        for(int i=0;i<3;++i)
            move(example[i],style.box((split-ew)/2,mid+123+i*52,ew,44));
        move(input,style.box(left+16,bottom+15,cw-32,48));
        move(length,style.box(left+8,bottom+67,118,34));
        move(send,style.box(split-left-110,bottom+64,98,37));
        move(release,style.box(split+22,h-73,w-split-44,41));
        InvalidateRect(root,nullptr,FALSE);
    }
    void paintButton(const DRAWITEMSTRUCT &item){
        const auto id=item.CtlID;
        const bool hot=item.itemState&(ODS_HOTLIGHT|ODS_SELECTED);
        const bool disabled=item.itemState&ODS_DISABLED;
        auto dc=item.hDC;RECT r=item.rcItem;
        const bool prompt=id>=Example1 && id<=Example3;
        const bool action=id==Send;
        auto color=action?(running?warn:lime):id==Length?field:field;
        if(action && disabled)color=RGB(78,93,75);
        else if(hot && !disabled)color=action?ink:over;
        auto edge=(item.itemState&ODS_FOCUS)?mint:action||id==Length?color:line;
        fill(dc,r,id==Release?pane:action||id==Length?field:bg);
        rounded(dc,r,style.px(9),color,edge);
        auto textColor=disabled?(action?RGB(208,222,195):dim):action?dark:id==Length?muted:ink;
        if(prompt){
            r.left+=style.px(17);r.right-=style.px(17);
            style.text(dc,L"↗",r,Style::Title,lime,DT_RIGHT);r.right-=style.px(28);
        }
        style.text(dc,contents(item.hwndItem),r,id==Length?Style::Small:prompt?Style::Body:Style::Bold,
                   textColor,prompt?DT_LEFT:DT_CENTER);
    }
    void paint(HDC target){
        using F=Style;
        if(!w||!h)return;
        RECT bounds{};GetClientRect(root,&bounds);
        HDC dc=CreateCompatibleDC(target);
        auto bitmap=CreateCompatibleBitmap(target,bounds.right,bounds.bottom);
        HGDIOBJ old=SelectObject(dc,bitmap);
        fill(dc,bounds,bg);fill(dc,style.box(split,0,w-split+2,h+2),pane);
        fill(dc,style.box(split,0,1,h),line);
        fill(dc,style.box(left,78,cw,1),line);
        style.mark(dc,left,25,10);
        style.say(dc,left+41,18,83,40,L"BMLX",F::Title);
        style.say(dc,left+117,18,cw-248,40,L"Qwen 4  ·  35B-A3B",F::Bold,muted);
        if(empty){
            style.say(dc,0,mid,split,20,L"CHAT LOCAL",F::Label,lime,DT_CENTER);
            style.say(dc,0,mid+23,split,48,L"¿Qué quieres probar?",F::Hero,ink,DT_CENTER);
            style.say(dc,0,mid+74,split,26,L"Tus mensajes se quedan en este equipo.",F::Body,muted,DT_CENTER);
        }
        rounded(dc,style.box(left,bottom,cw,112),style.px(15),field,focused?RGB(94,126,103):line);
        const wstring hint=running?L"Esc para detener":L"Enter para enviar   ·   Mayús + Enter para otra línea";
        style.say(dc,left,bottom+119,cw,24,foot.empty()?hint:foot,F::Small,foot.empty()?dim:muted,DT_CENTER);
        const int sx=split+23,sw=w-sx-23;
        auto pair=[&](int y,const wstring &a,const wstring &b,COLORREF color=ink){
            style.say(dc,sx,y,sw,25,a,F::Small,muted);
            style.say(dc,sx,y,sw,25,b,F::Bold,color,DT_RIGHT);
        };
        auto rule=[&](int y){fill(dc,style.box(sx,y,sw,1),line);};
        rounded(dc,style.box(sx,34,10,10),style.px(5),running?mint:lime,running?mint:lime);
        style.say(dc,sx+19,20,sw-20,36,phase,F::Bold,running?mint:lime);
        rule(78);
        const int gap=h<680?27:32;
        style.say(dc,sx,96,sw,21,L"GENERACIÓN",F::Label,muted);
        style.say(dc,sx,120,sw,47,progress.generated>1?num(progress.rate(),2):L"—",F::Metric);
        style.say(dc,sx,122,sw,46,L"tokens/s",F::Body,muted,DT_RIGHT);
        pair(175,L"Primer token",progress.first?num(progress.first,2)+L" s":L"—");
        pair(175+gap,L"Respuesta",std::to_wstring(progress.generated)+L" tokens");
        pair(175+2*gap,L"RAM del proceso",num(progress.ram/double(GiB),2)+L" GiB");
        const int ctx=180+3*gap;
        auto used=progress.used+progress.generated;
        pair(ctx,L"Contexto",grouped(used)+L" / "+grouped(context));
        auto bar=style.box(sx,ctx+31,sw,5);
        rounded(dc,bar,style.px(2),line,line);
        if(used){
            bar.right=bar.left+std::max<int>(style.px(4),int((bar.right-bar.left)*used/context));
            rounded(dc,bar,style.px(2),mint,mint);
        }
        int section=ctx+(h<680?53:65);
        rule(section);
        style.say(dc,sx,section+14,sw,21,L"MODELO EN SSD",F::Label,muted);
        pair(section+43,L"Q4_K_M",num(bytes/double(GiB),2)+L" GiB");
        pair(section+43+gap,L"Bloques",grouped(blocks));
        pair(section+43+gap*2,L"Expertos",grouped(ssd::total));
        pair(section+43+gap*3,L"Bloque L1",L"32 KiB");
        pair(section+43+gap*4,L"CPU",L"AVX2  ·  4 hilos",mint);
        BitBlt(target,0,0,bounds.right,bounds.bottom,dc,0,0,SRCCOPY);
        SelectObject(dc,old);DeleteObject(bitmap);DeleteDC(dc);
    }

    void sendNotice(Notice e)const{
        auto n=std::make_unique<Notice>(std::move(e));
        if(PostMessageW(root,Update,0,LPARAM(n.get())))n.release();
    }
    void begin(){
        string question=narrow(contents(input));
        if(question.find_first_not_of(" \t\r\n")==string::npos)return;
        messages.push_back(question);
        SetWindowTextW(input,L"");
        empty=false;running=true;cancel=false;
        phase=L"Preparando";foot.clear();progress={};update();
        if(messages.size()>1)appendRich(history,L"\r\r",ink);
        appendRich(history,L"TÚ\r",mint,true);
        appendRich(history,wide(question)+L"\r\r",ink);
        appendRich(history,L"QWEN 4\r",lime,true);
        try{
            task=std::thread([this]{
                Notice e;e.finished=true;
                try{
                    auto result=session.run(messages,maximum,context,cancel,
                        [this](const Progress &p,std::string_view piece){
                            sendNotice(Notice{p,string(piece),{},false,false,false});
                        });
                    e.current=result;e.piece=std::move(result.answer);
                    e.limited=result.terminal==Words;
                }catch(const Interrupted &){e.stopped=true;}
                catch(const std::exception &problem){e.error=problem.what();}
                sendNotice(std::move(e));
            });
        }catch(const std::exception &e){
            Notice n;n.finished=true;n.error=e.what();process(n);
        }
    }
    void process(Notice &e){
        if(!e.finished){
            progress=e.current;
            if(!closing){
                phase=cancel?L"Deteniendo":progress.generated?L"Generando":L"Leyendo mensaje";
                if(!e.piece.empty())appendRich(history,wide(e.piece),ink);
                InvalidateRect(root,nullptr,FALSE);
            }
            return;
        }
        if(task.joinable())task.join();
        running=false;
        if(closing){DestroyWindow(root);return;}
        resident=session.loaded();lastUse=now();
        if(e.stopped||!e.error.empty()){
            messages.pop_back();
            phase=e.stopped?L"Detenido":L"Revisar mensaje";
            appendRich(history,L"\r"+(e.stopped?wstring(L"Respuesta detenida."):wide(e.error)),warn);
            foot=L"Este turno quedó fuera del historial del modelo.";
            if(!e.stopped){session.release();resident=false;}
        }else{
            progress=e.current;
            if(progress.omitted)messages.erase(messages.begin(),messages.begin()+2*progress.omitted);
            messages.push_back(std::move(e.piece));
            phase=L"Listo";
            if(messages.back().empty())appendRich(history,L"El modelo terminó sin generar texto.",muted);
            if(e.limited)foot=L"Se alcanzó el límite de "+std::to_wstring(maximum)+L" tokens.";
            else if(progress.omitted)foot=L"Se omitieron "+std::to_wstring(progress.omitted)+L" turnos antiguos por el límite de contexto.";
            else if(progress.reused)foot=grouped(progress.reused)+L" tokens del historial reutilizados.";
        }
        progress.ram=working();
        update();SetFocus(input);
    }
    void stop(){
        if(!running)return;
        cancel=true;phase=L"Deteniendo";EnableWindow(send,FALSE);
        InvalidateRect(root,nullptr,FALSE);
    }
    void unload(){
        if(running || !resident)return;
        session.release();resident=false;
        progress.ram=working();progress.used=progress.generated=0;
        progress.first=progress.last=0;
        phase=L"RAM liberada";
        foot=L"Los fragmentos siguen en el SSD.";
        update();
    }
    void menu(){
        HMENU pop=CreatePopupMenu();
        for(U n:{64u,128u,192u,384u,768u,1024u}){
            auto caption=std::to_wstring(n)+L" tokens";
            AppendMenuW(pop,MF_STRING|(n==maximum?MF_CHECKED:0)|(n>=context?MF_GRAYED:0),n,caption.c_str());
        }
        RECT r{};GetWindowRect(length,&r);
        U n=TrackPopupMenu(pop,TPM_RETURNCMD|TPM_LEFTALIGN|TPM_BOTTOMALIGN,r.left,r.top,0,root,nullptr);
        DestroyMenu(pop);
        if(n && n<context){maximum=n;foot.clear();update();}
        SetFocus(input);
    }
    void command(int id,int event){
        if(id==Input){
            if(event==EN_SETFOCUS || event==EN_KILLFOCUS){
                focused=event==EN_SETFOCUS;
                InvalidateRect(root,nullptr,FALSE);
            }
            if(event==EN_CHANGE && !running){
                EnableWindow(send,GetWindowTextLengthW(input)>0);
                if(!foot.empty()){foot.clear();InvalidateRect(root,nullptr,FALSE);}
            }
            return;
        }
        if(event!=BN_CLICKED)return;
        if(id==Send && running){stop();return;}
        if(running)return;
        if(id==Send)begin();
        else if(id==NewChat){
            messages.clear();session.clear();progress={};progress.ram=working();
            empty=true;phase=L"Listo";foot.clear();
            SetWindowTextW(history,L"");SetWindowTextW(input,L"");
            update();SetFocus(input);
        }else if(id==Release){unload();SetFocus(input);}
        else if(id==Length)menu();
        else if(id>=Example1 && id<=Example3){
            SetWindowTextW(input,prompts[id-Example1]);update();SetFocus(input);
            SendMessageW(input,EM_SETSEL,WPARAM(-1),-1);
        }
    }
    LRESULT dispatch(UINT msg,WPARAM wp,LPARAM lp){
        switch(msg){
            case WM_SIZE:
                if(wp!=SIZE_MINIMIZED)layout();
                return 0;
            case WM_GETMINMAXINFO:{
                auto &info=*reinterpret_cast<MINMAXINFO*>(lp);
                info.ptMinTrackSize={style.px(830),style.px(625)};
                return 0;
            }
            case WM_DPICHANGED:{
                auto r=reinterpret_cast<const RECT*>(lp);
                font(HIWORD(wp));
                SetWindowPos(root,nullptr,r->left,r->top,r->right-r->left,r->bottom-r->top,SWP_NOZORDER|SWP_NOACTIVATE);
                return 0;
            }
            case WM_ERASEBKGND:return 1;
            case WM_PAINT:{
                PAINTSTRUCT ps{};HDC dc=BeginPaint(root,&ps);paint(dc);EndPaint(root,&ps);return 0;
            }
            case WM_PRINTCLIENT:paint(HDC(wp));return 0;
            case WM_DRAWITEM:paintButton(*reinterpret_cast<const DRAWITEMSTRUCT*>(lp));return TRUE;
            case WM_CTLCOLOREDIT:case WM_CTLCOLORSTATIC:
                if(HWND(lp)==input){
                    auto dc=HDC(wp);SetTextColor(dc,ink);SetBkColor(dc,field);
                    return LRESULT(editorBrush.h);
                }
                break;
            case WM_COMMAND:command(LOWORD(wp),HIWORD(wp));return 0;
            case Update:{
                std::unique_ptr<Notice> notice(reinterpret_cast<Notice*>(lp));
                process(*notice);return 0;
            }
            case WM_TIMER:
                if(wp==1 && !running && resident && now()-lastUse>120)unload();
                return 0;
            case WM_CLOSE:
                if(!running)DestroyWindow(root);
                else {closing=true;stop();}
                return 0;
            case WM_DESTROY:KillTimer(root,1);PostQuitMessage(0);return 0;
        }
        return DefWindowProcW(root,msg,wp,lp);
    }
    static LRESULT CALLBACK proc(HWND h,UINT msg,WPARAM wp,LPARAM lp){
        auto *app=reinterpret_cast<Window*>(GetWindowLongPtrW(h,GWLP_USERDATA));
        if(msg==WM_NCCREATE){
            app=static_cast<Window*>(reinterpret_cast<CREATESTRUCTW*>(lp)->lpCreateParams);
            app->root=h;
            SetWindowLongPtrW(h,GWLP_USERDATA,LONG_PTR(app));
        }
        if(!app)return DefWindowProcW(h,msg,wp,lp);
        try{return app->dispatch(msg,wp,lp);}
        catch(const std::exception &e){
            MessageBoxW(h,wide(e.what()).c_str(),L"BMLX · Qwen 4",MB_ICONERROR);
            return 0;
        }
    }
    void start(){
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        INITCOMMONCONTROLSEX ic{sizeof(ic),ICC_STANDARD_CLASSES};
        InitCommonControlsEx(&ic);
        check(LoadLibraryExW(L"Msftedit.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32),
              "Windows no pudo abrir el control de texto.");
        const auto &m=session.open();
        bytes=m.fileBytes;blocks=m.plan.blocks+ssd::total*ssd::tiles;
        session.release();
        style.reset(GetDpiForSystem());
        WNDCLASSEXW wc{};wc.cbSize=sizeof wc;wc.lpfnWndProc=proc;
        wc.hInstance=GetModuleHandleW(nullptr);wc.hCursor=LoadCursorW(nullptr,IDC_ARROW);
        wc.lpszClassName=L"BmlxQwen4Nativo";
        wc.hIcon=LoadIconW(wc.hInstance,MAKEINTRESOURCEW(1));
        if(!wc.hIcon)wc.hIcon=LoadIconW(nullptr,IDI_APPLICATION);
        check(RegisterClassExW(&wc),"No se pudo registrar la ventana.");
        RECT area{};SystemParametersInfoW(SPI_GETWORKAREA,0,&area,0);
        int width=std::min<int>(area.right-area.left,style.px(1120));
        int height=std::min<int>(area.bottom-area.top,style.px(776));
        int x=(area.right+area.left-width)/2,y=(area.bottom+area.top-height)/2;
        check(CreateWindowExW(0,wc.lpszClassName,L"BMLX  ·  Qwen 4  ·  Modelo completo",
            WS_OVERLAPPEDWINDOW|WS_CLIPCHILDREN,x,y,width,height,nullptr,nullptr,wc.hInstance,this),
            "No se pudo abrir la ventana.");
        BOOL darkMode=TRUE;
        DwmSetWindowAttribute(root,20,&darkMode,sizeof darkMode);
        DwmSetWindowAttribute(root,35,&bg,sizeof bg);
        create();progress.ram=working();
    }
    bool handle(MSG &m){
        if(m.message==WM_KEYDOWN){
            if(m.wParam==VK_ESCAPE && running){stop();return true;}
            if(m.wParam=='N' && (GetKeyState(VK_CONTROL)&0x8000)){
                command(NewChat,BN_CLICKED);return true;
            }
            if(m.wParam==VK_TAB && IsDialogMessageW(root,&m))return true;
        }
        TranslateMessage(&m);DispatchMessageW(&m);return true;
    }
};
} // namespace q4::ui
namespace q4 {
inline int window(const Options &options){
    ui::Window app(options);
    app.start();ShowWindow(app.root,SW_SHOW);UpdateWindow(app.root);
    MSG m{};
    for(;;){
        BOOL r=GetMessageW(&m,nullptr,0,0);
        if(r<=0)return r<0?1:int(m.wParam);
        app.handle(m);
    }
}
} // namespace q4
