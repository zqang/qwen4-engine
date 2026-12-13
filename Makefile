# NMake. Run through build.bat (vcvars64 + CUDA 13.5). Outputs in build\.
CXXFLAGS = /nologo /std:c++17 /O2 /EHsc /utf-8 /MT /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS /Isrc /Ivendor
# CUDA flags fixed in PLAN.md section 2; cudart is linked statically.
NVCC = "$(CUDA_PATH)\bin\nvcc.exe"
NVFLAGS = -std=c++17 -O3 -arch=sm_86 -lineinfo -DNOMINMAX -DWIN32_LEAN_AND_MEAN -D_CRT_SECURE_NO_WARNINGS -Xcompiler /utf-8,/MT -Isrc $(NVEXTRA)
CUDALIB = /LIBPATH:"$(CUDA_PATH)\lib\x64" cudart_static.lib
B = build

all: $(B)\q4e.exe $(B)\q4e_test.exe $(B)\refdump.exe $(B)\front_check.exe

$(B)\q4e.exe: $(B)\main.obj $(B)\server.obj $(B)\chat.obj $(B)\grammar.obj $(B)\gguf.obj $(B)\tok.obj $(B)\httplib.obj $(B)\engine.obj
	link /nologo /out:$@ $** ws2_32.lib bcrypt.lib $(CUDALIB)

$(B)\q4e_test.exe: $(B)\q4e_test.obj $(B)\gguf.obj $(B)\tok.obj $(B)\spike.obj
	link /nologo /out:$@ $** bcrypt.lib $(CUDALIB)

$(B)\front_check.exe: tests\front_check.cpp src\chat.cpp src\chat.h src\sampler.h src\grammar.cpp src\grammar.h
	cl $(CXXFLAGS) /W3 /Fo$(B)\ /Fe$@ tests\front_check.cpp src\chat.cpp src\grammar.cpp

$(B)\refdump.exe: tools\refdump.cpp vendor\llama-headers\llama.h
	cl $(CXXFLAGS) /W3 /Ivendor\llama-headers /Fo$(B)\refdump.obj /Fe$@ tools\refdump.cpp

$(B)\main.obj: src\main.cpp src\gguf.h src\log.h src\server.h src\engine.h src\tok.h vendor\httplib.h
	cl $(CXXFLAGS) /W3 /c /Fo$@ src\main.cpp
$(B)\server.obj: src\server.cpp src\server.h src\chat.h src\grammar.h src\sampler.h src\engine.h src\tok.h vendor\httplib.h
	cl $(CXXFLAGS) /W3 /c /Fo$@ src\server.cpp
$(B)\chat.obj: src\chat.cpp src\chat.h
	cl $(CXXFLAGS) /W3 /c /Fo$@ src\chat.cpp
$(B)\grammar.obj: src\grammar.cpp src\grammar.h
	cl $(CXXFLAGS) /W3 /c /Fo$@ src\grammar.cpp
$(B)\gguf.obj: src\gguf.cpp src\gguf.h
	cl $(CXXFLAGS) /W3 /c /Fo$@ src\gguf.cpp
$(B)\tok.obj: src\tok.cpp src\tok.h src\gguf.h src\unicode_tables.inc
	cl $(CXXFLAGS) /W3 /c /Fo$@ src\tok.cpp
$(B)\httplib.obj: vendor\httplib.cpp vendor\httplib.h
	cl $(CXXFLAGS) /w /c /Fo$@ vendor\httplib.cpp
$(B)\q4e_test.obj: tools\q4e_test.cpp src\gguf.h src\quant.h src\tok.h
	cl $(CXXFLAGS) /W3 /c /Fo$@ tools\q4e_test.cpp

$(B)\engine.obj: src\engine.cu src\engine.h src\cuda\matvec.cuh src\quant.h src\gguf.h src\kld.h src\log.h
	$(NVCC) $(NVFLAGS) -c -o $@ src\engine.cu
$(B)\spike.obj: tools\spike.cu src\cuda\matvec.cuh src\quant.h src\gguf.h
	$(NVCC) $(NVFLAGS) -c -o $@ tools\spike.cu

clean:
	-del /q $(B)\*.obj $(B)\*.exe 2>nul
