#define _GNU_SOURCE
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *detect_arch(void) {
    __builtin_cpu_init();

    // 1. AMD Zen generations (newest to oldest)
#if __GNUC__ >= 16
    if (__builtin_cpu_is("znver6")) return "znver6";
#endif
    if (__builtin_cpu_is("znver5")) return "znver5";
    if (__builtin_cpu_is("znver4")) return "znver4";
    if (__builtin_cpu_is("znver3")) return "znver3";
    if (__builtin_cpu_is("znver2")) return "znver2";

    // 2. Intel Server & Desktop/Laptop (newest/most capable to oldest)
    if (__builtin_cpu_is("graniterapids") || __builtin_cpu_is("graniterapids-d"))
        return "graniterapids";
    if (__builtin_cpu_is("sapphirerapids") || __builtin_cpu_is("emeraldrapids"))
        return "sapphirerapids";
    if (__builtin_cpu_is("icelake-server") || __builtin_cpu_is("icelake-client") ||
        __builtin_cpu_is("tigerlake") || __builtin_cpu_is("rocketlake"))
        return "icelake-server";
    if (__builtin_cpu_is("arrowlake-s") || __builtin_cpu_is("arrowlake") ||
        __builtin_cpu_is("lunarlake") || __builtin_cpu_is("pantherlake"))
        return "arrowlake-s";
    if (__builtin_cpu_is("alderlake") || __builtin_cpu_is("raptorlake") ||
        __builtin_cpu_is("meteorlake") || __builtin_cpu_is("sierraforest"))
        return "alderlake";
    if (__builtin_cpu_is("skylake-avx512") || __builtin_cpu_is("cascadelake") ||
        __builtin_cpu_is("cooperlake"))
        return "skylake-avx512";
    if (__builtin_cpu_is("skylake"))
        return "skylake";
    if (__builtin_cpu_is("broadwell"))
        return "broadwell";
    if (__builtin_cpu_is("haswell"))
        return "haswell";

    // 3. Generic microarchitecture level fallbacks (future or unrecognized CPUs)
    if (__builtin_cpu_supports("x86-64-v4")) return "x86-64-v4";
    if (__builtin_cpu_supports("x86-64-v3")) return "x86-64-v3";

    return "x86-64-v2";
}

int main(int argc, char **argv) {
    printf("%s\n", detect_arch());
    return 1;

    char self_path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (len == -1) {
        perror("readlink(/proc/self/exe)");
        return 1;
    }
    self_path[len] = '\0';

    // Allow manual override via environment variable for testing/benchmarking
    const char *arch = getenv("FORCE_CPU_ARCH");
    if (!arch || arch[0] == '\0') {
        arch = detect_arch();
    }

    char *dir = dirname(self_path);
    char target_bin[PATH_MAX];
    int written = snprintf(target_bin, sizeof(target_bin), "%s/bin/myapp.%s", dir, arch);
    if (written < 0 || (size_t)written >= sizeof(target_bin)) {
        fprintf(stderr, "Path too long\n");
        return 1;
    }

    // Fallback to x86-64-v2 if the specific binary wasn't packaged
    if (access(target_bin, X_OK) != 0) {
        snprintf(target_bin, sizeof(target_bin), "%s/bin/myapp.x86-64-v2", dir);
    }

    execv(target_bin, argv);

    fprintf(stderr, "Failed to execute %s: %s\n", target_bin, strerror(errno));
    return 1;
}
