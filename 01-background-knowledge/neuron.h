#ifndef __NEURON_H__
#define __NEURON_H__

#define MAX_WEIGHTS 100

struct neuron {
    double weights[MAX_WEIGHTS];
    int weight_count;
    double bias;
    double delta;  // 用于反向传播的delta值
    double output; // 前向传播的输出
};

double feedforward(struct neuron *n, double *inputs);
double sigmoid(double x);
double dot(double *w, double *x, int n);


#endif