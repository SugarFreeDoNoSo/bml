#include "window.hpp"
using namespace q4;
using namespace q4::ui;

// Local integration harness for the same Win32 controls and message loop.
// The test window is never shown or brought to the foreground.
static void snapshot(Window &a,const fs::path &path){
    RECT r{};GetClientRect(a.root,&r);
    HDC screen=GetDC(nullptr),dc=CreateCompatibleDC(screen);
    BITMAPINFO bi{};
    auto &h=bi.bmiHeader;
    h.biSize=sizeof h;h.biWidth=r.right;h.biHeight=-r.bottom;h.biPlanes=1;h.biBitCount=32;
    void *pixels=nullptr;
    HBITMAP bitmap=CreateDIBSection(screen,&bi,DIB_RGB_COLORS,&pixels,nullptr,0);
    check(bitmap && pixels,"No se pudo crear la captura.");
    auto old=SelectObject(dc,bitmap);
    a.paint(dc);
    for(HWND item=GetWindow(a.root,GW_CHILD);item;item=GetWindow(item,GW_HWNDNEXT)){
        if(!(GetWindowLongPtrW(item,GWL_STYLE)&WS_VISIBLE))continue;
        RECT box{};GetWindowRect(item,&box);
        MapWindowPoints(nullptr,a.root,reinterpret_cast<POINT*>(&box),2);
        int state=SaveDC(dc);
        IntersectClipRect(dc,box.left,box.top,box.right,box.bottom);
        SetViewportOrgEx(dc,box.left,box.top,nullptr);
        SendMessageW(item,WM_PRINT,WPARAM(dc),PRF_CLIENT|PRF_ERASEBKGND|PRF_NONCLIENT);
        RestoreDC(dc,state);
    }
    GdiFlush();
    BITMAPFILEHEADER hdr{};hdr.bfType=0x4d42;
    hdr.bfOffBits=sizeof hdr+sizeof h;hdr.bfSize=hdr.bfOffBits+r.right*r.bottom*4;
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<char*>(&hdr),sizeof hdr);
    out.write(reinterpret_cast<char*>(&h),sizeof h);
    out.write(reinterpret_cast<char*>(pixels),hdr.bfSize-hdr.bfOffBits);
    SelectObject(dc,old);DeleteObject(bitmap);DeleteDC(dc);ReleaseDC(nullptr,screen);
    check(bool(out),"Fallo al guardar la captura.");
}
static void pending(Window &a){
    MSG m{};
    while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE))a.handle(m);
}
static void idle(Window &a){
    const double start=now();
    while(a.running){
        check(now()-start<240,"Tiempo de respuesta agotado.");
        MsgWaitForMultipleObjects(0,nullptr,FALSE,500,QS_ALLINPUT);
        pending(a);
    }
}
static void enter(Window &a,const wchar_t *s){
    SetWindowTextW(a.input,s);
    SendMessageW(a.input,WM_KEYDOWN,VK_RETURN,0);
    SendMessageW(a.input,WM_CHAR,VK_RETURN,0);
    pending(a);
    check(a.running,"Enter no inició la inferencia.");
}
int wmain(int argc,wchar_t **argv)try{
    check(argc>=3,"ventana <modelo> <carpeta> [--vista]");
    Options args(1,argv);args.folder=fs::path(argv[1]);
    const fs::path folder(argv[2]);
    fs::create_directories(folder);
    Window a(args);a.start();pending(a);
    check(a.empty && !IsWindowEnabled(a.send),"Estado inicial incorrecto.");
    snapshot(a,folder/L"inicio.bmp");
    SendMessageW(a.example[0],BM_CLICK,0,0);
    check(contents(a.input)==prompts[0],"El ejemplo no llegó al editor.");
    check(IsWindowEnabled(a.send),"El ejemplo no habilitó el botón Enviar.");
    RECT old{};GetWindowRect(a.root,&old);
    SetWindowPos(a.root,nullptr,0,0,a.style.px(830),a.style.px(625),SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
    snapshot(a,folder/L"compacta.bmp");
    SetWindowPos(a.root,nullptr,0,0,old.right-old.left,old.bottom-old.top,SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
    if(argc==4 && std::wstring_view(argv[3])==L"--vista"){
        DestroyWindow(a.root);printf("PASS preview\n");return 0;
    }
    enter(a,L"¿Cuál es la capital de Chile? Responde en una frase.");idle(a);
    check(a.resident && a.messages.size()==2 && a.messages[1]=="La capital de Chile es Santiago." &&
          contents(a.history).find(L"Santiago")!=wstring::npos,"Primera respuesta incorrecta.");
    enter(a,L"¿En qué país está esa ciudad? Responde solo con el nombre del país.");idle(a);
    check(a.messages.size()==4 && a.messages[3]=="Chile." && a.progress.reused==69,
          "No se conservó el historial.");
    snapshot(a,folder/L"chat.bmp");
    SendMessageW(a.release,BM_CLICK,0,0);
    check(!a.session.loaded() && a.messages.size()==4,"No se liberó la memoria.");
    SendMessageW(a.newchat,BM_CLICK,0,0);
    check(a.empty && a.messages.empty() && contents(a.history).empty(),"No se pudo limpiar.");
    enter(a,L"Escribe un cuento largo.");
    SendMessageW(a.send,BM_CLICK,0,0);idle(a);
    check(a.messages.empty() && a.phase==L"Detenido","Cancelación incorrecta.");
    SendMessageW(a.newchat,BM_CLICK,0,0);
    enter(a,L"¿Cuál es la capital de Chile? Responde en una frase.");idle(a);
    check(a.messages.size()==2 && a.progress.reused==0 && a.messages[1]=="La capital de Chile es Santiago.",
          "Estado incorrecto después de cancelar.");
    a.lastUse=now()-121;SendMessageW(a.root,WM_TIMER,1,0);
    check(!a.resident && !a.session.loaded(),"No se liberó el modelo inactivo.");
    enter(a,L"Escribe una lista de ciudades.");
    SendMessageW(a.root,WM_CLOSE,0,0);idle(a);
    check(!IsWindow(a.root),"La ventana sigue abierta.");
    printf("PASS preview send repeat reuse=69 release reset cancel recover idle close\n");
    return 0;
}catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return 1;}
