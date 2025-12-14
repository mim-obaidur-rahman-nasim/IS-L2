% =========================================================
% IS-Lab 2: Multi-Layer Perceptron for Function Approximation
% =========================================================

clc;
clear;
close all;

%% 1. Generate input data (20 samples between 0 and 1)
x = linspace(0,1,20);     % Input vector (1x20)

%% 2. Desired output (target function)
y = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x)) / 2;

%% 3. Network structure
H = 6;        % Number of hidden neurons (between 4 and 8)
eta = 0.05;   % Learning rate
epochs = 5000;

%% 4. Initialize weights and biases
W1 = randn(H,1);     % Weights: input -> hidden
b1 = randn(H,1);     % Biases: hidden layer

W2 = randn(1,H);     % Weights: hidden -> output
b2 = randn(1);       % Bias: output neuron

%% 5. Training using Backpropagation
for epoch = 1:epochs
    total_error = 0;
    
    for i = 1:length(x)
        
        % -------- Forward propagation --------
        h = tanh(W1*x(i) + b1);       % Hidden layer output
        y_hat = W2*h + b2;            % Output neuron (linear)
        
        % -------- Error calculation --------
        e = y(i) - y_hat;
        total_error = total_error + e^2;
        
        % -------- Backpropagation --------
        delta_out = e;   % Linear activation derivative = 1
        delta_hidden = (1 - h.^2) .* (W2' * delta_out);
        
        % -------- Weight updates --------
        W2 = W2 + eta * delta_out * h';
        b2 = b2 + eta * delta_out;
        
        W1 = W1 + eta * delta_hidden * x(i);
        b1 = b1 + eta * delta_hidden;
        
    end
    
    % Mean Squared Error
    mse(epoch) = total_error / length(x);
end

disp('Training complete');

%% 6. Test the trained network
y_pred = zeros(size(x));
for i = 1:length(x)
    h = tanh(W1*x(i) + b1);
    y_pred(i) = W2*h + b2;
end

%% 7. Plot results
figure;
plot(x, y, 'r', 'LineWidth', 2); hold on;
plot(x, y_pred, 'b--', 'LineWidth', 2);
grid on;
xlabel('Input x');
ylabel('Output y');
legend('Target function','MLP approximation');
title('MLP Function Approximation');

%% 8. Plot training error
figure;
plot(mse, 'LineWidth', 2);
grid on;
xlabel('Epoch');
ylabel('Mean Squared Error');
title('Training Error Convergence');
