// neural_network_complete.c
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

#include "neural_network.h"
#include "neuron.h"

// 颜色定义
#define COLOR_GREEN "\033[1;32m"
#define COLOR_RED "\033[1;31m"
#define COLOR_BLUE "\033[1;34m"
#define COLOR_YELLOW "\033[1;33m"
#define COLOR_RESET "\033[0m"

#define MAX_WEIGHTS 100
#define LEARNING_RATE 0.5
#define EPOCHS 100000


double sigmoid_derivative(double x) {
    return x * (1.0 - x);
}

// 初始化网络权重
void initialize_network(struct neural_network *net) {
    // 设置权重数量
    net->h1.weight_count = 2;
    net->h2.weight_count = 2;
    net->o1.weight_count = 2;
    
    // 随机初始化权重和偏置
    srand(time(NULL));
    
    for (int i = 0; i < net->h1.weight_count; i++) {
        net->h1.weights[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0; // -1 到 1
    }
    net->h1.bias = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    
    for (int i = 0; i < net->h2.weight_count; i++) {
        net->h2.weights[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }
    net->h2.bias = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    
    for (int i = 0; i < net->o1.weight_count; i++) {
        net->o1.weights[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }
    net->o1.bias = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

// 反向传播训练
void train_network(struct neural_network *net, double *inputs, double target) {
    // 前向传播
    double out_h1 = feedforward(&(net->h1), inputs);
    double out_h2 = feedforward(&(net->h2), inputs);
    double hidden_outputs[2] = {out_h1, out_h2};
    double output = feedforward(&(net->o1), hidden_outputs);
    
    // 计算输出层误差和delta
    double error = target - output;
    net->o1.delta = error * sigmoid_derivative(output);
    
    // 计算隐藏层delta
    net->h1.delta = net->o1.delta * net->o1.weights[0] * sigmoid_derivative(out_h1);
    net->h2.delta = net->o1.delta * net->o1.weights[1] * sigmoid_derivative(out_h2);
    
    // 更新输出层权重和偏置
    for (int i = 0; i < net->o1.weight_count; i++) {
        net->o1.weights[i] += LEARNING_RATE * net->o1.delta * hidden_outputs[i];
    }
    net->o1.bias += LEARNING_RATE * net->o1.delta;
    
    // 更新隐藏层权重和偏置
    for (int i = 0; i < net->h1.weight_count; i++) {
        net->h1.weights[i] += LEARNING_RATE * net->h1.delta * inputs[i];
    }
    net->h1.bias += LEARNING_RATE * net->h1.delta;
    
    for (int i = 0; i < net->h2.weight_count; i++) {
        net->h2.weights[i] += LEARNING_RATE * net->h2.delta * inputs[i];
    }
    net->h2.bias += LEARNING_RATE * net->h2.delta;
}

// 训练AND逻辑
void train_and_logic(struct neural_network *net) {
    printf(COLOR_YELLOW "训练AND逻辑网络..." COLOR_RESET "\n");
    
    double training_data[][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {1.0, 0.0, 0.0},
        {1.0, 1.0, 1.0}
    };
    
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        for (int i = 0; i < 4; i++) {
            double inputs[] = {training_data[i][0], training_data[i][1]};
            double target = training_data[i][2];
            train_network(net, inputs, target);
        }
        
        // 每1000轮显示一次进度
        if (epoch % 1000 == 0) {
            double total_error = 0.0;
            for (int i = 0; i < 4; i++) {
                double inputs[] = {training_data[i][0], training_data[i][1]};
                double target = training_data[i][2];
                double output = neural_network_feedforward(net, inputs);
                total_error += fabs(target - output);
            }
            printf("  轮次 %d, 平均误差: %.4f\n", epoch, total_error / 4.0);
        }
    }
}

// 训练XOR逻辑
void train_xor_logic(struct neural_network *net) {
    printf(COLOR_YELLOW "训练XOR逻辑网络..." COLOR_RESET "\n");
    
    double training_data[][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 1.0, 1.0},
        {1.0, 0.0, 1.0},
        {1.0, 1.0, 0.0}
    };
    
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        for (int i = 0; i < 4; i++) {
            double inputs[] = {training_data[i][0], training_data[i][1]};
            double target = training_data[i][2];
            train_network(net, inputs, target);
        }
        
        // 每1000轮显示一次进度
        if (epoch % 1000 == 0) {
            double total_error = 0.0;
            for (int i = 0; i < 4; i++) {
                double inputs[] = {training_data[i][0], training_data[i][1]};
                double target = training_data[i][2];
                double output = neural_network_feedforward(net, inputs);
                total_error += fabs(target - output);
            }
            printf("  轮次 %d, 平均误差: %.4f\n", epoch, total_error / 4.0);
        }
    }
}

// 测试函数
void test_logic_gate(struct neural_network *net, const char* gate_name, double test_cases[][3], int num_cases) {
    printf("\n测试%s逻辑:\n", gate_name);
    
    int all_passed = 1;
    for (int i = 0; i < num_cases; i++) {
        double input1 = test_cases[i][0];
        double input2 = test_cases[i][1];
        double expected = test_cases[i][2];
        
        double inputs[] = {input1, input2};
        double output = neural_network_feedforward(net, inputs);
        
        int result = (output > 0.5) ? 1 : 0;
        int passed = (result == (int)expected);
        
        printf("  %s(%.0f, %.0f) = %.3f -> %d (期望: %.0f) - %s\n",
               gate_name, input1, input2, output, result, expected,
               passed ? "通过" : "失败");
        
        all_passed &= passed;
    }
    
    if (all_passed) {
        printf(COLOR_GREEN "✅ %s逻辑测试全部通过！\n" COLOR_RESET, gate_name);
    } else {
        printf(COLOR_RED "❌ 部分%s逻辑测试失败！\n" COLOR_RESET, gate_name);
    }
}

void print_network_weights(struct neural_network *net, const char* network_name) {
    printf("\n%s权重:\n", network_name);
    printf("  隐藏层h1: w1=%.3f, w2=%.3f, bias=%.3f\n", 
           net->h1.weights[0], net->h1.weights[1], net->h1.bias);
    printf("  隐藏层h2: w1=%.3f, w2=%.3f, bias=%.3f\n", 
           net->h2.weights[0], net->h2.weights[1], net->h2.bias);
    printf("  输出层o1: w1=%.3f, w2=%.3f, bias=%.3f\n", 
           net->o1.weights[0], net->o1.weights[1], net->o1.bias);
}

int main(void) {
    printf(COLOR_BLUE "=== 带训练的神经网络测试 ===\n" COLOR_RESET);
    
    // 测试AND逻辑
    printf("\n" COLOR_BLUE "1. AND逻辑网络训练和测试" COLOR_RESET "\n");
    struct neural_network and_net;
    initialize_network(&and_net);
    train_and_logic(&and_net);
    print_network_weights(&and_net, "AND网络");
    
    double and_cases[][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {1.0, 0.0, 0.0},
        {1.0, 1.0, 1.0}
    };
    test_logic_gate(&and_net, "AND", and_cases, 4);
    
    // 测试XOR逻辑
    printf("\n" COLOR_BLUE "2. XOR逻辑网络训练和测试" COLOR_RESET "\n");
    struct neural_network xor_net;
    initialize_network(&xor_net);
    train_xor_logic(&xor_net);
    print_network_weights(&xor_net, "XOR网络");
    
    double xor_cases[][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 1.0, 1.0},
        {1.0, 0.0, 1.0},
        {1.0, 1.0, 0.0}
    };
    test_logic_gate(&xor_net, "XOR", xor_cases, 4);
    
    printf(COLOR_BLUE "\n=== 训练和测试完成 ===\n" COLOR_RESET);
    return 0;
}