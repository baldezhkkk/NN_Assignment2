% Підготовка вхідних та цільових даних (послідовності)
X = {5 4 3 2}; % Вхідний сигнал
T = {10 20 30 40}; % Цільовий вихід

% Створення адаптивної лінійної мережі
net = linearlayer(1:3, 0.01);

% Підготовка даних з урахуванням затримок
[Xs, Xi, Ai, Ts] = preparets(net, X, T);

% Налаштування параметрів навчання
net.trainParam.epochs = 1000;
net.trainParam.goal = 0.001;

% Навчання мережі
net = train(net, Xs, Ts, Xi, Ai);

% Тестування навченої мережі
Y = sim(net, Xs, Xi);

%% Дослідження впливу кількості блоків затримки
X = {5 4 3 2};
T = {10 20 30 40};

fprintf('Дослідження кількості блоків затримки:\n');
for d = 1:3
    net_d = linearlayer(1:d, 0.01);
    [Xs_d, Xi_d, Ai_d, Ts_d] = preparets(net_d, X, T);
    net_d.trainParam.epochs = 1000;
    net_d.trainParam.goal   = 1e-6;
    net_d = train(net_d, Xs_d, Ts_d, Xi_d, Ai_d);
    Y_d   = sim(net_d, Xs_d, Xi_d);
    Y_mat = cat(2, Y_d{:});
    T_mat = cat(2, Ts_d{:});
    mse   = mean((T_mat - Y_mat).^2);
    fprintf('  Блоків: %d | MSE: %.2e\n', d, mse);
end
