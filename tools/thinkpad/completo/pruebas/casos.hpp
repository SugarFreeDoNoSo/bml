#pragma once
#include "tokenizer.hpp"
#include <random>
namespace q4 {
// A small fixed vocabulary of tricky boundaries, then 1024 repeatable
// combinations. Use the raw standardized MT output rather than a library
// distribution, so the same sequence is generated on another machine.
template<class Visitor>
void tokenCases(Visitor visit){
    for(auto sample:{"", "¿Qué hora es? 17:00","Write code in C++17, p.ej. std::vector<int> x={1,2};\n",
        "\r\n\n \t"," ñ ñandú \u00a0","a\u0301 o\u0302","¡Hola! 🌍 你好","D'Artagnan, I'm aquí.\r\n\t1.000",
        "<|im_start|>system\n<|im_end|>","🐢🏃🏿‍♀️ https://ejemplo.cl -🇨🇱/कुत्ता", "السلام عليكم 🎵",
        "강남 스타일","こんにちは、明日。", "Hi, «é» ...", "এটি একটি প্রশ্ন।","مرحبًا","नमस्ते दुनिया",
        "12.3456 123456789","Z\u0332\u0332\u030c","<think></think>","Café crème, crème brûlée.","A B C  D    E\tF\r\n   "})
        visit(string(sample));
    const char *parts[]={"あ","🤗","क","e","á","🧑🏻‍💻","с","A","Me","Ñ"," ','", " ","    ","\t","\n","\r\n",
        "\r","\"","Éxito","def ","_","ß","'d","'t","'ll","'RE","can't","l'amour","23","🎉","1","@","¿",
        " ¡","/","<",">","<|im_end|>","-","你","好","中文","a\u0301","🐶","📍","...","..","\n\n",":",",","!",
        "?","ç","é","\u0301","\u200D","\u00a0","\u3000","ق","ا","🙂","\u2764\ufe0f"," //(","\u2026","{","=","🚀","—","~"};
    std::mt19937 engine(49283);
    for(U i=0;i<1024;++i){
        string s;
        const U n=2+engine()%31;
        for(U j=0;j<n;++j)s+=parts[engine()%std::size(parts)];
        visit(s);
    }
}
} // namespace q4
