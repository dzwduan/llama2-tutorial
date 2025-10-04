#include <math.h>
#include "neuron.h"

#define MAX_W  1000


// 实现 sigmoid , dot, feedforward, 使用double

double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

double dot(double *w, double *x, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += w[i] * x[i];
    return sum;
}


double feedforward(struct neuron *n, double *inputs)
{
    return sigmoid(dot(n->weights, inputs, n->weight_count) + n->bias);
}
