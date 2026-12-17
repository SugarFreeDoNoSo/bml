#pragma once
#include "cli.hpp"
#include <commctrl.h>
#include <richedit.h>
#include <uxtheme.h>
#include <dwmapi.h>
#include <cwchar>

namespace q4::ui {
using std::wstring;
constexpr COLORREF bg=RGB(17,21,22),pane=RGB(23,29,30),field=RGB(31,38,39),
    over=RGB(41,51,51),line=RGB(50,61,60),ink=RGB(239,244,240),
    muted=RGB(163,178,175),dim=RGB(132,151,148),lime=RGB(195,247,132),
    mint=RGB(127,217,204),warn=RGB(255,167,146),dark=RGB(26,39,22);
inline wstring num(double v,int digits=1){
    wchar_t buf[64];
    swprintf(buf,64,L"%.*f",digits,v);
    wstring s(buf);std::replace(s.begin(),s.end(),L'.',L',');return s;
}
inline wstring grouped(L n){
    wstring s=std::to_wstring(n);
    for(int i=int(s.size())-3;i>0;i-=3)s.insert(size_t(i),L".");
    return s;
}
struct Brush {
    HBRUSH h;
    explicit Brush(COLORREF color):h(CreateSolidBrush(color)){}
    Brush(const Brush&)=delete;
    ~Brush(){DeleteObject(h);}
    operator HBRUSH()const{return h;}
};
inline void fill(HDC dc,RECT r,COLORREF color){
    Brush b(color);FillRect(dc,&r,b);
}
inline void rounded(HDC dc,RECT r,int rad,COLORREF color,COLORREF edge){
    auto pen=CreatePen(PS_SOLID,1,edge);
    Brush brush(color);
    HGDIOBJ oldPen=SelectObject(dc,pen),oldBrush=SelectObject(dc,brush);
    RoundRect(dc,r.left,r.top,r.right,r.bottom,rad*2,rad*2);
    SelectObject(dc,oldPen);SelectObject(dc,oldBrush);
    DeleteObject(pen);
}
struct Style {
    int dpi=96;
    enum Face { Small,Label,Body,Bold,Title,Hero,Metric,Count };
    HFONT fonts[Count]{};
    int px(int n)const{return MulDiv(n,dpi,96);}
    int units(int n)const{return MulDiv(n,96,dpi);}
    RECT box(int x,int y,int w,int h)const{return {px(x),px(y),px(x+w),px(y+h)};}
    void reset(int value){
        dpi=value;
        const int sizes[]={13,12,16,15,20,32,34};
        for(int i=0;i<Count;++i){
            if(fonts[i])DeleteObject(fonts[i]);
            fonts[i]=CreateFontW(-px(sizes[i]),0,0,0,i==Small||i==Body?400:600,
                FALSE,FALSE,FALSE,DEFAULT_CHARSET,OUT_DEFAULT_PRECIS,CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY,DEFAULT_PITCH,L"Segoe UI");
        }
    }
    ~Style(){for(auto f:fonts)if(f)DeleteObject(f);}
    void text(HDC dc,const wstring &s,RECT r,Face font=Body,COLORREF color=ink,UINT align=DT_LEFT)const{
        HGDIOBJ old=SelectObject(dc,fonts[font]);
        SetBkMode(dc,TRANSPARENT);SetTextColor(dc,color);
        DrawTextW(dc,s.c_str(),int(s.size()),&r,align|DT_SINGLELINE|DT_VCENTER|DT_NOPREFIX|DT_END_ELLIPSIS);
        SelectObject(dc,old);
    }
    void say(HDC dc,int x,int y,int w,int h,const wstring &s,Face f=Body,COLORREF c=ink,UINT a=DT_LEFT)const{
        text(dc,s,box(x,y,w,h),f,c,a);
    }
    void mark(HDC dc,int x,int y,int unit)const{
        // A compact grid of rows, with one tile selected.
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            COLORREF c=i+j==1?mint:((i==2 && j==0)||(i==0 && j==2))?line:lime;
            rounded(dc,box(x+i*unit,y+j*unit,unit-2,unit-2),px(2),c,c);
        }
    }
};

inline wstring contents(HWND h){
    wstring s(GetWindowTextLengthW(h)+1,0);
    auto n=GetWindowTextW(h,s.data(),int(s.size()));
    s.resize(n);return s;
}
inline void setFont(HWND h,HFONT f){SendMessageW(h,WM_SETFONT,WPARAM(f),TRUE);}
inline void move(HWND h,RECT r){
    MoveWindow(h,r.left,r.top,r.right-r.left,r.bottom-r.top,TRUE);
}
inline void appendRich(HWND h,const wstring &s,COLORREF c,bool label=false){
    if(s.empty())return;
    SendMessageW(h,EM_SETSEL,WPARAM(-1),-1);
    CHARFORMAT2W f{};
    f.cbSize=sizeof f;
    f.dwMask=CFM_FACE|CFM_SIZE|CFM_COLOR|CFM_BOLD;
    f.dwEffects=label?CFE_BOLD:0;
    f.yHeight=label?185:250;
    f.crTextColor=c;
    wcscpy(f.szFaceName,L"Segoe UI");
    SendMessageW(h,EM_SETCHARFORMAT,SCF_SELECTION,LPARAM(&f));
    SendMessageW(h,EM_REPLACESEL,FALSE,LPARAM(s.c_str()));
    SendMessageW(h,EM_SCROLLCARET,0,0);
}
} // namespace q4::ui
