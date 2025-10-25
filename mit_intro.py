### Here we introduce the basics of ml

import torch 

interger = torch.tensor(1234)
decimal = torch.tensor(3.4)
# the above just numbers and not vectors

# Define a 4 dimensional tenor matrix
matrix = torch.randn(2, 2, 2, 2)
count_100 = torch.tensor(range(100))
tensor_1d = torch.tensor([1, 2, 3, 4])

matrix.item()
assert isinstance(matrix, torch.Tensor), "Matrix must be a torch Tensor object"
assert matrix.ndim == 2

matrix = torch.zeros(10, 3, 256, 256)
assert isinstance(matrix, torch.Tensor), "Tensor object"
assert matrix.ndim == 4, "must have 4 dimensions"

row_vec = matrix[1]
row_vec.shape
col_vec = matrix[:, 1]
scalar = matrix[0, 1]


# y = x^2
# Example: x = 3.0
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()  # Compute the gradient

dy_dx = x.grad
print("dy_dx of y=x^2 at x=3.0 is: ", dy_dx)
assert dy_dx == 6.0


### Function minimization with autograd and gradient descent ###
import matplotlib.pyplot as plt
# Initialize a random value for our intial x
x = torch.randn(1)
print(f"Initializing x={x.item()}")

learning_rate = 1e-2  # Learning rate
history = []
x_f = 4  # Target value


# We will run gradient descent for a number of iterations. At each iteration, we compute the loss,
#   compute the derivative of the loss with respect to x, and perform the update.
for i in range(500):
    x = torch.tensor([x], requires_grad=True)

    c = (x - x_f)**2 # Compute the loss as the square of the difference between x and x_f
    loss = c

    # Backpropagate through the loss to compute gradients
    loss.backward()
    l1 = x.grad

    # Update x with gradient descent
    x = x.item() - learning_rate * x.grad

    history.append(x.item())

# Plot the evolution of x as we optimize toward x_f!
plt.plot(history)
plt.plot([0, 500], [x_f, x_f])
plt.legend(('Predicted', 'True'))
plt.xlabel('Iteration')
plt.ylabel('x value')
plt.show()
