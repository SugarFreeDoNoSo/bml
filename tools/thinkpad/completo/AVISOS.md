# Referencias de implementación

El programa local se desarrolló para el esquema Qwen4-35B-A3B Q4_K_M. La disposición de los expertos procede del banco BMLX v2 de este repositorio. El orden de las operaciones se contrastó con la revisión `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9` del [control de llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9). El ejecutable se construye sin sus bibliotecas ni sus cabeceras.

La aproximación polinómica en `math.hpp` usa los coeficientes de la función exponencial optimizada de Arm empleada por ese control. Se conserva el aviso de sus autores.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

La tabla de categorías de caracteres se obtuvo a partir de Unicode 15.0.0 mediante `unicodedata.category`. Las transiciones codifican letra, número, marca, espacio y el resto de los caracteres. Véase la [licencia de datos de Unicode](https://www.unicode.org/license.txt).

Los binarios locales y los pesos del modelo se mantienen fuera del repositorio. Para las condiciones de los pesos, consulta la [ficha de la revisión utilizada](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06).
