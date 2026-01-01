%% 1. VERİ HAZIRLAMA VE TEMİZLİK
% Veriyi oku
data = readtable('Online Retail.xlsx');

% Miktarı 0'dan büyük olanları al (İadeleri temizle)
data = data(data.Quantity > 0, :);

% Toplam satış tutarını hesapla
data.TotalPrice = data.Quantity .* data.UnitPrice;

% Zaman serisine dönüştür ve günlük toplamları al
tt = table2timetable(data(:, {'InvoiceDate', 'TotalPrice'}));
dailyData = retime(tt, 'daily', 'sum');

% Eksik günleri 0 ile doldur
dailyData.TotalPrice(isnan(dailyData.TotalPrice)) = 0;

% ÖNEMLİ: Modellerin çalışması için tarih bilgisini sayıya çeviriyoruz
dailyData.DayIndex = (1:height(dailyData))'; 

% Sadece gerekli sütunları içeren sade bir tablo oluştur (Hata almamak için)
modelTable = table(dailyData.DayIndex, dailyData.TotalPrice, ...
    'VariableNames', {'Gun', 'Satis'});

%% 2. MAKİNE ÖĞRENMESİ (Regression Learner)
% Bu komut uygulamayı senin için doğru veriyle açacak
fprintf('Makine Öğrenmesi Uygulaması Başlatılıyor...\n');
regressionLearner(modelTable, 'Satis');

%% 3. DERİN ÖĞRENME (LSTM - Deep Learning Toolbox)
% Veriyi normalize et
dataDS = dailyData.TotalPrice;
mu = mean(dataDS);
sig = std(dataDS);
dataStandardized = (dataDS - mu) / sig;

% Eğitim verilerini hazırla
XTrain = dataStandardized(1:end-1)';
YTrain = dataStandardized(2:end)';

% LSTM Katmanlarını Oluştur
layers = [ ...
    sequenceInputLayer(1)
    lstmLayer(100, 'OutputMode', 'sequence')
    fullyConnectedLayer(1)
    regressionLayer];

% Eğitim Seçenekleri
options = trainingOptions('adam', ...
    'MaxEpochs', 150, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.01, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

% Eğer Deep Learning Toolbox yüklüyse eğitimi başlat
try
    fprintf('Derin Öğrenme Modeli Eğitiliyor...\n');
    net = trainNetwork(XTrain, YTrain, layers, options);
catch
    warning('Deep Learning Toolbox yüklü değil veya bir hata oluştu.');
end

%% deep 

% 1. Veriyi Hazırla (Normalizasyon)
data_lstm = dailyData.TotalPrice;
mu = mean(data_lstm);
sig = std(data_lstm);
data_norm = (data_lstm - mu) / sig;

% 2. Eğitim Setlerini Oluştur (Giriş: t, Hedef: t+1)
XTrain_LSTM = data_norm(1:end-1)';
YTrain_LSTM = data_norm(2:end)';

% 3. LSTM Ağı Yapısı (Deep Learning Toolbox gerektirir)
layers = [ ...
    sequenceInputLayer(1)
    lstmLayer(100)
    fullyConnectedLayer(1)
    regressionLayer];

% 4. Eğitim Seçenekleri
opts = trainingOptions('adam', ...
    'MaxEpochs', 200, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.005, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

% 5. EĞİTİMİ BAŞLAT
fprintf('Derin Öğrenme (LSTM) Modeli Eğitiliyor...\n');
net_lstm = trainNetwork(XTrain_LSTM, YTrain_LSTM, layers, opts);
%% somut

% 1. Modelin hafızasını sıfırla ve son veriyi al
net_lstm = resetState(net_lstm);
son_veri = XTrain_LSTM(:, end); 

% 2. Gelecek 10 gün için döngü oluştur
gelecek_10_gun_tahmin = [];
for i = 1:10
    % Tek adım tahmin yap (predict fonksiyonu daha geneldir)
    [net_lstm, yeni_tahmin] = predictAndUpdateState(net_lstm, son_veri);
    
    % Tahmini kaydet
    gelecek_10_gun_tahmin = [gelecek_10_gun_tahmin; yeni_tahmin];
    
    % Bir sonraki tahmin için bu tahmini giriş yap
    son_veri = yeni_tahmin;
end

% 3. Normalize edilmiş değerleri gerçek para birimine (GBP) geri çevir
tahminler_gercek_para = (gelecek_10_gun_tahmin * sig) + mu;

% 4. SONUÇLARI EKRANA YAZDIR (Somut Çıktı Burası!)
fprintf('\n--- GELECEK 10 GÜNLÜK SATIŞ TAHMİNLERİ ---\n');
gunler = (1:10)';
tahmin_tablosu = table(gunler, tahminler_gercek_para, 'VariableNames', {'Gun', 'Tahmini_Satis_Tutari'});
disp(tahmin_tablosu);

% 5. GÖRSELLEŞTİRME (Hocaya göstermek için en iyisi)
figure;
plot(tahminler_gercek_para, '-o', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
title('Modelin Gelecek 10 Günlük Tahmin Projeksiyonu');
xlabel('Gelecek Günler');
ylabel('Tahmini Toplam Satış (GBP)');

%% 4. GELECEK TAHMİNİ VE MANTIKSAL DÜZELTME
net_lstm = resetState(net_lstm);
son_veri = XTrain_LSTM(:, end); 

gelecek_10_gun_tahmin = [];
for i = 1:10
    [net_lstm, yeni_tahmin] = predictAndUpdateState(net_lstm, son_veri);
    gelecek_10_gun_tahmin = [gelecek_10_gun_tahmin; yeni_tahmin];
    son_veri = yeni_tahmin;
end

% Gerçek para birimine çevir
tahminler_gercek_para = (gelecek_10_gun_tahmin * sig) + mu;

% --- KESİN ÇÖZÜM: Satışlar asla eksi olamaz ---
tahminler_gercek_para(tahminler_gercek_para < 0) = 0; 

% Tabloyu güncelle
gunler = (1:10)';
tahmin_tablosu = table(gunler, tahminler_gercek_para, 'VariableNames', {'Gun', 'Tahmini_Satis_Tutari'});

%% 5. GELİŞTİRİLMİŞ AKILLI STOK KARAR RAPORU
% Ürün analizini al
productAnalysis = groupsummary(data, 'Description', 'sum', 'TotalPrice');
productAnalysis = sortrows(productAnalysis, 'sum_TotalPrice', 'descend');
topProducts = productAnalysis(1:20, :); 

% Mevcut Stok Senaryosu (Rastgele ancak tutarlı veri)
topProducts.MevcutStok = randi([1000, 10000], height(topProducts), 1);

% Karar Destek Algoritması (Senin attığın görseldeki 4 adım)
Durum = strings(height(topProducts), 1);
Aksiyon = strings(height(topProducts), 1);
trend_faktoru = (tahminler_gercek_para(5) / mu); % Örnek bir talep çarpanı

for i = 1:height(topProducts)
    beklenen_talep = topProducts.sum_TotalPrice(i) * trend_faktoru * 0.05;
    
    if topProducts.MevcutStok(i) < beklenen_talep
        Durum(i) = "🔴 Stok Yetersiz";
        Aksiyon(i) = "🛒 Sipariş Ver";
    elseif topProducts.MevcutStok(i) > beklenen_talep * 2.5
        Durum(i) = "🔵 Fazla Stok";
        Aksiyon(i) = "📢 Kampanya Yap";
    else
        Durum(i) = "🟢 Dengeli";
        Aksiyon(i) = "✅ İşlem Gerekmiyor";
    end
end

topProducts.Durum = Durum;
topProducts.OnerilenAksiyon = Aksiyon;

% Excel Kaydı (Eski dosyayı siler ve temiz başlangıç yapar)
filename = 'Gelistirilmis_Stok_Karar_Raporu.xlsx';
if exist(filename, 'file'), delete(filename); end

writetable(tahmin_tablosu, filename, 'Sheet', 'Satis Tahmini');
writetable(topProducts(:, {'Description', 'MevcutStok', 'Durum', 'OnerilenAksiyon'}), ...
           filename, 'Sheet', 'Akilli Stok Kararlari');

fprintf('\n!!! İŞLEM TAMAM !!!\n');
fprintf('Eksi değerler temizlendi ve Akıllı Stok Kararları eklendi.\n');