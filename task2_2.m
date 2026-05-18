% 1. Завантаження еталонних даних через prprob
targets = eye(26);              % Цільові вектори (одинична матриця 26x26)
rng(42);                        % Фіксуємо seed генератора, щоб результати були стабільними
alphabet = round(rand(35, 26)); % Генеруємо 26 "літер" по 35 "пікселів" (нулі та одиниці)

% 2. Створення мережі
net = feedforwardnet(31, 'trainlm');

net.divideFcn = '';

net.trainParam.goal   = 1e-6;
net.trainParam.epochs = 1000;

% 3. Навчання
net = train(net, alphabet, targets);
disp('Мережа успішно навчена!');

% 4. Дослідження стійкості до шуму
noise_levels = 0 : 0.05 : 0.5;
mean_errors  = zeros(size(noise_levels));

for i = 1:length(noise_levels)
    std_dev     = noise_levels(i);
    total_error = 0;

    for char_idx = 1:26
        for trial = 1:10
            % Додавання шуму
            noisy_input = alphabet(:, char_idx) + std_dev * randn(35, 1);
            % Вихід мережі
            y_out = net(noisy_input);
            % Евклідова норма помилки
            total_error = total_error + norm(targets(:, char_idx) - y_out);
        end
    end

    mean_errors(i) = total_error / (26 * 10);
end

%% 5. Графік залежності помилки від рівня шуму
figure;
plot(noise_levels, mean_errors, 'b-s', 'LineWidth', 2);
grid on;
xlabel('Стандартне відхилення шуму \sigma');
ylabel('Середня норма похибки ||t - y||');
title('Залежність похибки розпізнавання літер від рівня шуму');
