// Minimal test harness: TEST(name) { ... } blocks with CHECK / CHECK_CLOSE; main runs all.
#pragma once

#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace testing {

struct Case {
    const char* name;
    std::function<void()> fn;
};

inline std::vector<Case>& cases() {
    static std::vector<Case> c;
    return c;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) { cases().push_back({name, std::move(fn)}); }
};

struct Failure : std::exception {
    std::string msg;
    explicit Failure(std::string m) : msg(std::move(m)) {}
    const char* what() const noexcept override { return msg.c_str(); }
};

inline int run_all() {
    int failed = 0;
    for (auto& c : cases()) {
        try {
            c.fn();
            std::printf("  ok   %s\n", c.name);
        } catch (const std::exception& e) {
            ++failed;
            std::printf("  FAIL %s: %s\n", c.name, e.what());
        }
    }
    std::printf("%zu tests, %d failed\n", cases().size(), failed);
    return failed == 0 ? 0 : 1;
}

}  // namespace testing

#define TEST(name)                                                        \
    static void test_##name();                                            \
    static testing::Registrar registrar_##name(#name, test_##name);       \
    static void test_##name()

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) throw testing::Failure(std::string("CHECK failed: ") + #cond +   \
                                            " at " __FILE__ ":" + std::to_string(__LINE__)); \
    } while (0)

#define CHECK_CLOSE(a, b, tol)                                                                 \
    do {                                                                                       \
        double _a = (a), _b = (b);                                                             \
        if (!(std::fabs(_a - _b) <= (tol)))                                                     \
            throw testing::Failure(std::string("CHECK_CLOSE failed: ") + #a + " = " +           \
                                   std::to_string(_a) + " vs " + #b + " = " + std::to_string(_b) + \
                                   " at " __FILE__ ":" + std::to_string(__LINE__));              \
    } while (0)

#define TEST_MAIN() int main() { return testing::run_all(); }
