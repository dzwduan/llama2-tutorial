#include "neuron.h"
#include <stdio.h>
#include <math.h>

// 颜色定义
#define COLOR_GREEN "\033[1;32m"
#define COLOR_RED "\033[1;31m"
#define COLOR_RESET "\033[0m"

// 测试函数声明
void test_sigmoid(void);
void test_dot(void);
void test_feedforward(void);
void print_test_result(const char* test_name, int passed);
void print_section_header(const char* section_name);

int main(void)
{
    printf("=== 神经元前向传播测试 ===\n\n");
    
    test_sigmoid();
    test_dot();
    test_feedforward();
    
    printf("\n=== 所有测试完成 ===\n");
    return 0;
}

void print_section_header(const char* section_name)
{
    printf("\n📊 %s:\n", section_name);
    printf("----------------------------------------\n");
}

void print_test_result(const char* test_name, int passed)
{
    if (passed) {
        printf(COLOR_GREEN "  ✓ %s: 通过" COLOR_RESET "\n", test_name);
    } else {
        printf(COLOR_RED "  ✗ %s: 失败" COLOR_RESET "\n", test_name);
    }
}

void test_sigmoid(void)
{
    print_section_header("测试 sigmoid 函数");
    
    int all_passed = 1;
    
    // 测试用例1: x = 0
    double result = sigmoid(0.0);
    int passed = fabs(result - 0.5) < 1e-10;
    print_test_result("sigmoid(0) = 0.5", passed);
    all_passed &= passed;
    
    // 测试用例2: x = 1
    result = sigmoid(1.0);
    double expected = 1.0 / (1.0 + exp(-1.0));
    passed = fabs(result - expected) < 1e-10;
    print_test_result("sigmoid(1) 数学正确性", passed);
    all_passed &= passed;
    
    // 测试用例3: x = -1
    result = sigmoid(-1.0);
    expected = 1.0 / (1.0 + exp(1.0));
    passed = fabs(result - expected) < 1e-10;
    print_test_result("sigmoid(-1) 数学正确性", passed);
    all_passed &= passed;
    
    // 测试用例4: 大正数
    result = sigmoid(10.0);
    passed = result > 0.999 && result < 1.0;
    print_test_result("sigmoid(10) 接近1", passed);
    all_passed &= passed;
    
    // 测试用例5: 大负数
    result = sigmoid(-10.0);
    passed = result > 0.0 && result < 0.0001;
    print_test_result("sigmoid(-10) 接近0", passed);
    all_passed &= passed;
    
    // 测试用例6: 输出范围
    result = sigmoid(10.0);
    passed = result > 0.0 && result < 1.0;
    print_test_result("sigmoid输出在(0,1)范围内", passed);
    all_passed &= passed;
    
    if (all_passed) {
        printf(COLOR_GREEN "\n  ✅ 所有sigmoid测试通过！" COLOR_RESET "\n");
    } else {
        printf(COLOR_RED "\n  ❌ 部分sigmoid测试失败！" COLOR_RESET "\n");
    }
}

void test_dot(void)
{
    print_section_header("测试 dot 函数");
    
    int all_passed = 1;
    
    // 测试用例1: 简单向量
    double w1[] = {1.0, 2.0, 3.0};
    double x1[] = {4.0, 5.0, 6.0};
    double result = dot(w1, x1, 3);
    double expected = 1.0*4.0 + 2.0*5.0 + 3.0*6.0;
    int passed = fabs(result - expected) < 1e-10;
    print_test_result("基本点积计算 [1,2,3]·[4,5,6]", passed);
    all_passed &= passed;
    
    // 测试用例2: 单位向量
    double w2[] = {1.0, 1.0, 1.0};
    double x2[] = {1.0, 1.0, 1.0};
    result = dot(w2, x2, 3);
    expected = 3.0;
    passed = fabs(result - expected) < 1e-10;
    print_test_result("单位向量点积 [1,1,1]·[1,1,1]", passed);
    all_passed &= passed;
    
    // 测试用例3: 零向量
    double w3[] = {0.0, 0.0, 0.0};
    double x3[] = {1.0, 2.0, 3.0};
    result = dot(w3, x3, 3);
    expected = 0.0;
    passed = fabs(result - expected) < 1e-10;
    print_test_result("零权重点积 [0,0,0]·[1,2,3]", passed);
    all_passed &= passed;
    
    // 测试用例4: 单个元素
    double w4[] = {2.5};
    double x4[] = {4.0};
    result = dot(w4, x4, 1);
    expected = 10.0;
    passed = fabs(result - expected) < 1e-10;
    print_test_result("单元素点积 [2.5]·[4.0]", passed);
    all_passed &= passed;
    
    // 测试用例5: 负数值
    double w5[] = {1.0, -2.0, 3.0};
    double x5[] = {-4.0, 5.0, -6.0};
    result = dot(w5, x5, 3);
    expected = 1.0*(-4.0) + (-2.0)*5.0 + 3.0*(-6.0);
    passed = fabs(result - expected) < 1e-10;
    print_test_result("含负数的点积 [1,-2,3]·[-4,5,-6]", passed);
    all_passed &= passed;
    
    if (all_passed) {
        printf(COLOR_GREEN "\n  ✅ 所有dot测试通过！" COLOR_RESET "\n");
    } else {
        printf(COLOR_RED "\n  ❌ 部分dot测试失败！" COLOR_RESET "\n");
    }
}

void test_feedforward(void)
{
    print_section_header("测试 feedforward 函数");
    
    int all_passed = 1;
    
    // 测试用例1: 简单的AND逻辑神经元
    struct neuron and_neuron;
    and_neuron.weight_count = 2;
    and_neuron.weights[0] = 1.0;
    and_neuron.weights[1] = 1.0;
    and_neuron.bias = -1.5;  // 使得当两个输入都是1时输出接近1
    
    double inputs1[] = {1.0, 1.0};
    double result = feedforward(&and_neuron, inputs1);
    int passed = result > 0.5;  // AND(1,1) 应该为真
    print_test_result("AND神经元 (1,1) 输出>0.5", passed);
    all_passed &= passed;
    
    double inputs2[] = {0.0, 1.0};
    result = feedforward(&and_neuron, inputs2);
    passed = result < 0.5;  // AND(0,1) 应该为假
    print_test_result("AND神经元 (0,1) 输出<0.5", passed);
    all_passed &= passed;
    
    // 测试用例2: 带偏置的神经元
    struct neuron custom_neuron;
    custom_neuron.weight_count = 3;
    custom_neuron.weights[0] = 0.5;
    custom_neuron.weights[1] = -0.5;
    custom_neuron.weights[2] = 1.0;
    custom_neuron.bias = 0.5;
    
    double inputs3[] = {1.0, 2.0, 3.0};
    result = feedforward(&custom_neuron, inputs3);
    double z = dot(custom_neuron.weights, inputs3, 3) + custom_neuron.bias;
    double expected = sigmoid(z);
    passed = fabs(result - expected) < 1e-10;
    print_test_result("自定义神经元数学正确性", passed);
    all_passed &= passed;
    
    // 测试用例3: 零权重和偏置
    struct neuron zero_neuron;
    zero_neuron.weight_count = 2;
    zero_neuron.weights[0] = 0.0;
    zero_neuron.weights[1] = 0.0;
    zero_neuron.bias = 0.0;
    
    double inputs4[] = {10.0, 20.0};
    result = feedforward(&zero_neuron, inputs4);
    passed = fabs(result - 0.5) < 1e-10;
    print_test_result("零权重神经元输出0.5", passed);
    all_passed &= passed;
    
    // 测试用例4: 输出范围检查
    struct neuron range_neuron;
    range_neuron.weight_count = 1;
    range_neuron.weights[0] = 10.0;  // 大权重
    range_neuron.bias = 0.0;
    
    double inputs5[] = {2.0};
    result = feedforward(&range_neuron, inputs5);
    passed = result > 0.0 && result < 1.0;
    print_test_result("feedforward输出在(0,1)范围内", passed);
    all_passed &= passed;
    
    if (all_passed) {
        printf(COLOR_GREEN "\n  ✅ 所有feedforward测试通过！" COLOR_RESET "\n");
    } else {
        printf(COLOR_RED "\n  ❌ 部分feedforward测试失败！" COLOR_RESET "\n");
    }
}