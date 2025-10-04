#include "neural_network.h"


/**

输入层 (2个特征) 
       ↓
隐藏层 (2个神经元: h1, h2) 
       ↓
输出层 (1个神经元: o1)

用于解决非线性可分问题，如xor
*/
double neural_network_feedforward(struct neural_network *net, double *x)
{
    double out_h1 = feedforward(&net->h1, x); 
    double out_h2 = feedforward(&net->h2, x);
    double hidden_outputs[2] = {out_h1, out_h2};

    double out_o1 = feedforward(&net->o1, hidden_outputs);

    return out_o1;
}