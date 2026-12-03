#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int run(const char *command)
{
    puts(command);
    fflush(stdout);
    return system(command) != 0;
}

int main(int argc, char **argv)
{
    const int execute = argc == 2 && strcmp(argv[1], "run") == 0;
    if (argc > 2 || (argc == 2 && !execute && strcmp(argv[1], "build") != 0))
    {
        fprintf(stderr, "usage: build-driver [build|run]\n");
        return 1;
    }

    FILE *dependency = fopen("third-party/LuisaCompute/CMakeLists.txt", "r");
    if (dependency == NULL)
    {
        if (run("git submodule update --init --recursive")) return 1;
    }
    else
    {
        fclose(dependency);
    }

    if (run("cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release")) return 1;

    return run(execute
        ? "cmake --build build --config Release --target laxwell_run --parallel"
        : "cmake --build build --config Release --target laxwell --parallel");
}
