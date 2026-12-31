# Neural Networks from Scratch

## Overview

A progressive implementation of fundamental neural network and machine learning algorithms using Python and NumPy, without relying on deep learning frameworks or automatic differentiation.

The project focuses on mathematical foundations, numerical correctness, computational efficiency, and systematic verification.

## Implemented Features

- Vector and matrix operations
- NumPy broadcasting
- ReLU activation
- Artificial neurons and fully connected layers
- Multi-layer forward propagation
- Vectorized batch processing
- Mean Squared Error (MSE)
- Single-parameter gradient descent
- Iterative training loops
- Multi-parameter gradient descent
- Numerical gradient checking using centered finite differences
- Single-layer backpropagation
- Analytical weight and bias gradients
- Analytical input gradients and backward gradient propagation
- Numerical verification of weight, bias and input gradients
- Multi-layer backpropagation
- Analytical gradient propagation through hidden layers
- Generalized numerical gradient checking using higher-order functions
- Numerical verification of all 26 trainable parameters

## Technical Approach

- Explicit mathematical derivations
- Vectorized NumPy implementations
- Assertion-based numerical verification
- Floating-point tolerance management
- Incremental development and testing

## Development Environment

- Python 3.14
- NumPy 2.5.4
- Linux
- Visual Studio Code Remote SSH

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Examples

```bash
python projects/01_numpy/07_forward.py
python projects/01_numpy/12_multi_parameter_gradient_descent.py
python projects/01_numpy/13_gradient_checking.py
python projects/01_numpy/14_backpropagation.py
python projects/01_numpy/15_multilayer_backpropagation.py
```

## Roadmap

- [x] NumPy and linear algebra foundations
- [x] Multi-layer forward propagation
- [x] Batch processing
- [x] Loss functions
- [x] Gradient descent
- [x] Numerical gradient checking
- [x] Single-layer backpropagation
- [x] Multi-layer backpropagation
- [x] Generalized numerical gradient checking
- [ ] End-to-end neural network training
- [ ] Validation on real-world datasets
- [ ] Computational performance analysis

## Numerical Validation

The analytical gradients of a fully connected 3-4-2 neural
network have been verified against centered finite differences.

- Trainable parameters verified: 26/26
- Maximum absolute gradient error: 3.34e-11
- Absolute tolerance: 1e-8
- Relative tolerance: 0
- Regression tests: 15/15 passed

## Project Status

Active development.
