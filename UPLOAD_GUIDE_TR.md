# NLPTRIO güvenli geliştirme ve GitHub akışı

Repository: https://github.com/sametalkan7/NLPTRIO

Bu proje artık Git ile takip ediliyor. GitHub arayüzünden dosyaları elle sürükleyip bırakmak yerine aşağıdaki akışı kullanın.

## 1. Çalışmaya başlamadan önce

```bash
git switch main
git pull --ff-only origin main
git switch -c kullanici/kisa-konu
```

`main` üzerinde doğrudan deneysel değişiklik yapmayın. Her iş için kısa ömürlü, açıklayıcı bir branch kullanın.

## 2. Değişiklikleri doğrulayın

Repository kökünde:

```bash
python -m py_compile NLPTRIO_experiments.py NLPTRIO_build_submission.py
python scripts/sync_colab.py --check
python scripts/results_manifest.py
python -m unittest discover -s tests -v
```

Sunum üreticisini ayrıca kontrol etmek için:

```bash
python NLPTRIO_build_submission.py --results nlptrio_results --output Team13_MidProject.pptx --skip-pdf
```

`--skip-pdf`, LibreOffice kurulu değilse yalnızca PowerPoint üretir.

## 3. Script ve notebook uyumu

`NLPTRIO_experiments.py` veya `NLPTRIO_build_submission.py` değiştiğinde Colab notebook içindeki kopyaları güncelleyin:

```bash
python scripts/sync_colab.py
python scripts/sync_colab.py --check
```

Notebook hücrelerindeki scriptleri elle kopyalamayın; senkron aracı kaynak dosyaları esas alır.

## 4. Ölçülmüş sonuçları güncelleme

`nlptrio_results/` altındaki CSV veya JSON dosyalarını yalnızca gerçek bir deney çalıştırması ürettiyse değiştirin. Sonuç değişikliği bilinçliyse önce bütünlük testlerini çalıştırın, ardından checksum manifestini yenileyin:

```bash
python scripts/results_manifest.py --update
python scripts/results_manifest.py
```

Pilot sonuçlarını final test sonucu gibi sunmayın. `--phase pilot` yalnız validation/dev metriği üretir; nihai karşılaştırma sabit fold ve seed protokolüyle `--phase full` gerektirir.

## 5. Commit, push ve inceleme

Birbirinden bağımsız değişiklikleri ayrı commit’lerde tutun:

```bash
git status
git add <dosyalar>
git commit -m "Kısa ve açıklayıcı mesaj"
git push -u origin <branch-adı>
```

GitHub Actions yeşil olduktan sonra branch için `main` hedefli pull request açın. Testler geçmeden veya ölçülmüş sonuçların kaynağı doğrulanmadan merge etmeyin.

## Güvenlik

- Şifre, token, `.env`, özel anahtar veya öğrenci numarası içeren kişisel belge yüklemeyin.
- İndirilen ham veri dosyasını ve büyük model checkpointlerini repoya eklemeyin.
- `*.pt`, `*.pth`, `*.safetensors`, `models/`, `checkpoints/` ve yerel veri klasörleri `.gitignore` ile dışarıda tutulur.
- Public veri örnekleri kullanılırken kaynak ve CC BY 4.0 atfını koruyun.
