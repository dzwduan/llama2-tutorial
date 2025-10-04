#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "neuron.h"

struct neural_network {
    struct neuron h1;
    struct neuron h2;
    struct neuron o1;
};

double neural_network_feedforward(struct neural_network *net, double *x);







#endif