% 1. Формування та дискретизація функції
f_sampling = 50; % Частота вимірювань (Гц)
dt = 1 / f_sampling; % Крок дискретизації
time = 0 : dt : 2.5; % Тривалість 2.5 сек

x_val = sin(2 * pi * time); % Вхідний сигнал x(t)
y_val = 2 * x_val + 3;      % Цільове перетворення y(t) = 2x(t)+3

% Перетворення у послідовності комірок
X = con2seq(x_val);
T = con2seq(y_val);

% 2. Створення адаптивної лінійної мережі
net = linearlayer(1:5, 0.001);

% 3. Підготовка даних та навчання
[Xs, Xi, Ai, Ts] = preparets(net, X, T);
net.trainParam.epochs = 1000;
net.trainParam.goal = 1e-6;
net = train(net, Xs, Ts, Xi, Ai);

%% 4. Моделювання та побудова графіка помилки
Y = sim(net, Xs, Xi);

Y_mat  = cat(2, Y{:});
Ts_mat = cat(2, Ts{:});
error  = Ts_mat - Y_mat;

figure;
plot(error, 'b', 'LineWidth', 1.5);
title('Похибка апроксимації y(t) = 2x(t)+3 адаптивною лінійною мережею');
xlabel('Відлік');
ylabel('Помилка');
grid on;
