% 1. Формування сигналу зі зміною частоти та дискретизації
t1 = 0 : 0.01 : 3;          % Перші 3 сек, крок 1/100 (100 Гц)
x1 = sin(2*pi*t1);

t2 = 3.025 : 0.025 : 5;     % Наступні 2 сек, крок 1/40 (40 Гц), ω=4π
x2 = sin(4*pi*t2);

x_total = [x1 x2];
X = con2seq(x_total);

% Цільовий вихід y(t) = 3x(t-1) + 1 (зміщення на 1 крок)
x_delayed = [0, x_total(1:end-1)];
y_total   = 3 * x_delayed + 1;
T = con2seq(y_total);

% 2. Створення адаптивної лінійної мережі
net = linearlayer(1:1, 0.001);

% 3. Підготовка даних та навчання
[Xs, Xi, Ai, Ts] = preparets(net, X, T);
net.trainParam.epochs = 2000;
net.trainParam.goal   = 1e-6;
net = train(net, Xs, Ts, Xi, Ai);

% 4. Моделювання
Y = sim(net, Xs, Xi);

Y_mat  = cat(2, Y{:});
Ts_mat = cat(2, Ts{:});
error  = Ts_mat - Y_mat;

%% Графіки
figure;

subplot(3,1,1);
plot(x_total, 'k', 'LineWidth', 1);
title('Сигнал x(t) зі зміною частоти та дискретизації');
ylabel('x(t)');
grid on;

subplot(3,1,2);
plot(Ts_mat, 'b', 'LineWidth', 1.5); hold on;
plot(Y_mat,  'r--', 'LineWidth', 1.2);
title('Цільова функція та реакція мережі');
legend('Ціль', 'Мережа');
ylabel('y(t)');
grid on;

subplot(3,1,3);
plot(error, 'g');
title('Значення помилки на виході мережі');
xlabel('Відлік');
ylabel('Помилка');
grid on;
