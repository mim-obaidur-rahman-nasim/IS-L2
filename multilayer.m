clc;
clear;
close all;

%% 1. Generate input data 
x = linspace(0,1,20); 

%% 2. Desired output 
y = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x)) / 2;

%% 3. Network structure
H = 4;        
eta = 0.05;   % Learning rate
epochs = 5000;

%% 4. Initialize weights and biases
W1 = randn(H,1);     
b1 = randn(H,1);     

W2 = randn(1,H);     
b2 = randn(1);       

%% 5. Training using Backpropagation
for epoch = 1:epochs
    total_error = 0;
    
    for i = 1:length(x)
        
        % Forward propagation 
        h = tanh(W1*x(i) + b1);       % Hidden layer output
        y_hat = W2*h + b2;            % Output neuron (linear)
        
        % Error calculation 
        e = y(i) - y_hat;
        total_error = total_error + e^2;
        
        %  Backpropagation 
        delta_out = e;   % Linear activation derivative = 1
        delta_hidden = (1 - h.^2) .* (W2' * delta_out);
        
        %  Weight updates 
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


