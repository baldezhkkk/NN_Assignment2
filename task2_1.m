% 1. Підготовка даних для XOR
X = [0 1 0 1;
    0 0 1 1];
T = [0 1 1 0];

% 2. Створення мережі
net = feedforwardnet(2, 'trainlm');

% Налаштування параметрів
net.trainParam.epochs = 1000;
net.trainParam.goal   = 1e-5;

% divideFcn = '' щоб всі дані йшли на навчання
net.divideFcn = '';

% 3. Навчання мережі
net = train(net, X, T);

% 4. Тестування
Y = sim(net, X);

disp('Вхідні комбінації:');
disp(X);
disp('Вивід мережі:');
disp(Y);
disp('Після округлення:');
disp(round(Y));

% Тест пари (0, 0)
result = net([0; 0]);
fprintf('0 XOR 0 = %d\n', round(result));
