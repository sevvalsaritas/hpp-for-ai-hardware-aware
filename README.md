# Tesla T4 Üzerinde Donanım Odaklı LLM Çıkarımı

**YZM 513 · Proje 2 · Track B: Çıkarım Optimizasyonu**

Bir dil modelinin ağırlıklarını daha az bitle saklamak, modeli hızlandırır mı yoksa yalnızca bellek ihtiyacını mı azaltır? Bu projede **Qwen2.5-1.5B-Instruct** modelini **NVIDIA Tesla T4** üzerinde çalıştırarak FP16, INT8 ve 4 bit NF4 yöntemlerini karşılaştırdım.

**Ana bulgu:** FP16, karşılaştırılan 12 iş yükünün tamamında en yüksek medyan toplam çıktı hızını verdi. NF4 en az tepe GPU belleğini kullandı. INT8 ise FP16’ya göre belleği azalttı ama bu kurulumda daha yavaş kaldı.

## Deney tasarımı

- **Temel çizgi:** FP16, grup boyutu 1, KV önbelleği açık; PyTorch derlemesiz çalıştırıldı ve SDPA math dikkat arka ucu kullanıldı.
- **Karşılaştırılan yöntemler:** FP16, bitsandbytes INT8 ve 4 bit NF4 ağırlık gösterimi.
- **İş yükü:** İstek başına 128, 512 veya 1.024 giriş tokenı; grup boyutu 1, 2, 4 veya 8. Performans ölçümünde her istek için 128 çıktı tokenı üretildi.
- **Ölçüm protokolü:** Her koşulda üç ısınma ve CUDA senkronizasyonuyla on zamanlı tekrar. Toplam **36 koşul ve 360 performans kaydı**.
- **Ölçütler:** İlk tokena kadar geçen süre, giriş işleme (*prefill*) ve devam üretimi (*decode*) hızları, toplam çıktı hızı, grubun tamamlanma gecikmesi, tepe GPU belleği ve yanıt kalitesi. GPU kullanım oranı ayrıca örneklendi.

## Temel sonuçlar

Aşağıdaki hız, gecikme ve bellek sonuçları **512 giriş tokenı ve sekizli istek grubu** içindir. Çıktı hızı, sekiz isteğin toplamıdır.

| Yöntem | Toplam çıktı (token/sn) | p50 gecikme (sn) | p95 gecikme (sn) | Tepe ayrılan bellek (GiB) | Tepe rezerve bellek (GiB) |
|---|---:|---:|---:|---:|---:|
| FP16 | **146,95** | **6,97** | **7,59** | 3,36 | 3,43 |
| INT8 | 40,58 | 25,24 | 25,42 | 2,17 | 2,25 |
| 4 bit NF4 | 107,51 | 9,53 | 10,09 | **1,61** | **1,67** |

Bu koşulda NF4, FP16’ya göre yaklaşık **%51 daha az tepe rezerve bellek** kullandı; toplam çıktı hızı ise **%27 daha düşüktü**.

**Yanıt kalitesi** ayrı bir deneyde, grup boyutu 1 ile ve aynı 100 GSM8K test sorusunda sayısal tam eşleşme üzerinden ölçüldü. FP16 ve INT8 **72/100**, NF4 **69/100** doğru verdi. Bu üç soruluk fark, yöntemlerin eşdeğer olduğunu ya da NF4’ün başka görevlerde daha düşük kalite vereceğini kanıtlamaz.

## GPU kullanımı ve kısa profil

| İş yükü: giriş tokenı / grup boyutu | FP16 | INT8 | NF4 |
|---|---:|---:|---:|
| 128 / 1 | %46 | %30 | %36 |
| 512 / 8 | %98 | %37 | %94 |

Bunlar `nvidia-smi` ile örneklenen **medyan GPU kullanım oranlarıdır**. VRAM doluluğunu göstermez ve yalnızca tablodaki iki iş yükünü kapsar.

512 giriş tokenı ve sekizli grup ile yapılan ayrı bir kısa profilde, **INT8’in FP16’ya göre ek decode süresinin yaklaşık %90’ı, GPU etkinliği kaydedilmeyen aralıklarda** geçti. Profil, süre farkının nerede biriktiğini gösterir; dönüşüm, çekirdek başlatma veya senkronizasyon maliyetlerinden hangisinin tek başına bu farkı oluşturduğunu kanıtlamaz.

## Dosyalar

| Dosya | İçerik |
|---|---|
| [YZM513_Benchmark_T4.ipynb](YZM513_Benchmark_T4.ipynb) | Ortam kurulumu, karşılaştırmalı ölçümler ve kalite değerlendirmesi |
| [YZM513_Akademik_Rapor_TR_v2.pdf](YZM513_Akademik_Rapor_TR_v2.pdf) | Türkçe rapor, grafikler, bulgular ve sınırlılıklar |
| [requirements.txt](requirements.txt) | Deneyde kullanılan Python paket sürümleri |
| [performance_raw_verified.csv](performance_raw_verified.csv) | 360 zamanlı performans kaydı |
| [performance_by_condition.csv](performance_by_condition.csv) | 36 koşulun hız, gecikme ve bellek özeti |
| [quality_by_question.csv](quality_by_question.csv) | Üç yöntemin soru bazında 300 kalite kaydı |
| [YZM513_GPU_Kullanim_Ozeti.csv](YZM513_GPU_Kullanim_Ozeti.csv) | İki iş yükünde, üç yöntem için GPU kullanım özeti |
| [YZM513_FP16_INT8_Profil_Ozeti.csv](YZM513_FP16_INT8_Profil_Ozeti.csv) | FP16 ve INT8 için kısa profil ölçümleri |

## Deneyi yeniden çalıştırma

1. Notebook’u **Google Colab**’da aç ve **Tesla T4** çalışma zamanını seç. İlk hücrede GPU’yu, CUDA ve PyTorch sürümlerini doğrula.
2. Notebook’un kurulum adımlarını ve `requirements.txt` içindeki sürümleri referans al. Kaydedilen PyTorch sürümü `2.14.1+cu130`; bunu kurmadan önce çalışma ortamında ilgili CUDA paketinin erişilebilirliğini kontrol et.
3. Drive kullanıyorsan notebook’taki proje dizinini kendi hesabına göre ayarla. Yeni koşuları boş bir sonuç dizinine kaydet ve tüm hücreleri topluca çalıştırmak yerine ilgili deney bölümlerini sırayla yürüt.
4. Sonuçları yalnızca incelemek istiyorsan **GPU gerekmez**. Depodaki CSV’leri doğrudan açabilirsin.

Model revizyonu: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

## Sınırlılıklar ve çıkarım

Sonuçlar bu model, yazılım ortamı ve Tesla T4 üzerinde **model yüklendikten sonra yapılan statik batch çıkarımı** için geçerli. Ağ ve kuyruk gecikmesini, ilk model yükleme süresini veya başka GPU’ları ölçmedim. Her koşulda on tekrar olduğundan p95, bir hizmet seviyesi garantisi değil. Kalite de yalnızca tek istekli GSM8K deneyinde ölçüldü.

**Karar:** Bu kurulumda öncelik toplam çıktı hızıysa FP16’yı, GPU belleği kısıtlıysa NF4’ü değerlendiririm. Yeni bir modelde veya GPU’da karar vermeden önce aynı karşılaştırmayı yeniden ölçerim.

## Kaynaklar

- [YZM 513 Proje 2 yönergesi](https://github.com/adaskin/hpc-for-ai-course/blob/main/projects/project2-hardware-aware-ai/project2_hardware-aware-ai.md)
- [Qwen2.5-1.5B-Instruct model kartı](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [LLM.int8()](https://arxiv.org/abs/2208.07339), [QLoRA ve NF4](https://arxiv.org/abs/2305.14314), [GSM8K](https://arxiv.org/abs/2110.16207)
