# Simple Cars Detector – sprawozdanie

**Temat:** Automatyczne wykrywanie pojazdów na ortofotomapie z wykorzystaniem modelu YOLO  
**Imię i nazwisko:** ………………………………  
**Data:** ………………………………

## 1. Cel ćwiczenia

Celem ćwiczenia było stworzenie aplikacji internetowej umożliwiającej automatyczne wykrywanie pojazdów na zdjęciach lotniczych i ortofotomapach. Aplikacja wykorzystuje język Python, framework Streamlit oraz model YOLO11n-obb. Zadanie obejmowało wczytywanie danych przestrzennych, wykrywanie pojazdów, wyświetlanie wyników na interaktywnym obrazie oraz odczytywanie współrzędnych wykrytych obiektów.

## 2. Wykorzystane technologie

| Technologia | Zastosowanie |
|---|---|
| Python | Główny język programowania |
| Streamlit | Interfejs aplikacji internetowej |
| Ultralytics YOLO11n-obb | Wykrywanie pojazdów i wyznaczanie obróconych ramek |
| Rasterio | Odczyt plików GeoTIFF oraz metadanych przestrzennych |
| NumPy | Przetwarzanie obrazu i obliczenia |
| Plotly | Interaktywny podgląd ortofotomapy |
| Pandas | Prezentacja wyników w tabeli |
| Pillow | Przetwarzanie i zmniejszanie obrazów |

## 3. Uruchomienie aplikacji

W pierwszej kolejności otwarto katalog projektu w terminalu systemu Windows. Podczas pierwszej próby uruchomienia pojawił się błąd `No module named streamlit`, który oznaczał brak wymaganej biblioteki w używanym środowisku Pythona.

Problem rozwiązano poprzez instalację zależności zapisanych w pliku `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Następnie uruchomiono aplikację:

```bash
python -m streamlit run app.py
```

Aplikacja uruchomiła się poprawnie. Interfejs jest dostępny w przeglądarce pod adresem [http://localhost:8501](http://localhost:8501).

## 4. Zasada działania aplikacji

### 4.1. Wczytywanie ortofotomapy

Aplikacja umożliwia wczytanie obrazu w formacie GeoTIFF. Biblioteka Rasterio odczytuje obraz wraz z informacjami dotyczącymi jego rozdzielczości, liczby pasm, układu współrzędnych i wielkości piksela w terenie. Interaktywny podgląd pozwala przybliżać oraz przesuwać obraz.

Parametry przykładowej ortofotomapy `centrum_10cm.tif` z instrukcji:

| Parametr | Wartość |
|---|---:|
| Wymiary obrazu | 8000 × 8000 px |
| Rozdzielczość terenowa | 0,10 m/px |
| Liczba pasm | 3 (RGB) |
| Układ współrzędnych | EPSG:2180 |
| Wymiary obszaru | 800 × 800 m |
| Powierzchnia | 640 000 m² (64 ha) |

Obliczenia:

- Długość boku obszaru: 8000 × 0,10 m = 800 m.
- Powierzchnia: 800 × 800 = 640 000 m² = 64 ha.
- Samochód o długości 4,5 m zajmuje około 4,5 / 0,10 = 45 pikseli.

### 4.2. Wykorzystanie modelu YOLO

Do wykrywania pojazdów zastosowano model YOLO11n-obb, trenowany na zbiorze zdjęć lotniczych i satelitarnych DOTA. Model umożliwia rozpoznawanie obiektów za pomocą obróconych prostokątów, dzięki czemu ramki mogą dopasowywać się do samochodów ustawionych pod różnymi kątami. W aplikacji uwzględniono dwie klasy: `small vehicle` oraz `large vehicle`.

### 4.3. Podział obrazu na kafelki

Analiza całej ortofotomapy jednocześnie wymaga zmniejszenia obrazu na wejściu modelu, przez co małe obiekty mogą zostać pominięte. W celu ograniczenia tego problemu obraz dzielony jest na mniejsze fragmenty (kafelki).

| Parametr | Wartość |
|---|---:|
| Rozmiar kafelka | 1024 × 1024 px |
| Zakładka sąsiednich kafelków | 128 px |
| Przesunięcie kolejnego kafelka | 896 px |
| Liczba kafelków dla przykładowej ortofotomapy | 9 × 9 = 81 |
| Minimalny próg wykrywania | 0,10 |
| Domyślny próg filtrowania wyników | 0,25 |

Zakładka pozwala ograniczyć pomijanie pojazdów znajdujących się na granicach kafelków. Aby ograniczyć podwójne zliczanie, aplikacja sprawdza położenie środka wykrytego obiektu względem wewnętrznego obszaru kafelka.

### 4.4. Wizualizacja i filtrowanie wyników

Wykryte pojazdy zaznaczane są żółtymi ramkami. Użytkownik może zmieniać próg pewności wykrywania bez ponownego wykonywania analizy. Wyniki przechowywane są w `st.session_state`.

Tabela wyników zawiera klasę pojazdu, pewność wykrycia, położenie środka ramki w pikselach oraz współrzędne X i Y w układzie mapy. Współrzędne obliczane są za pomocą transformacji zapisanej w metadanych GeoTIFF.

## 5. Wyniki i analiza

Aplikację udało się poprawnie uruchomić po zainstalowaniu zależności. Poniższe porównanie przedstawia przykładowe wyniki uzyskane przez autora instrukcji laboratoryjnej, a nie własny pomiar.

| Metoda analizy | Liczba wykrytych obiektów |
|---|---:|
| Analiza całego obrazu | 50 |
| Analiza z podziałem na 81 kafelków | 1423 |

![Porównanie liczby wykrytych obiektów](wykres_simple_cars_detector.png)

*Rys. 1. Porównanie liczby wykryć dla dwóch metod analizy ortofotomapy. Źródło: przykładowe wyniki z instrukcji laboratoryjnej.*

Po zastosowaniu kafelkowania liczba wykryć wzrosła o 1373, czyli około 28,46 razy w porównaniu z analizą całego obrazu. Wynika to przede wszystkim z zachowania większej szczegółowości fragmentów przekazywanych do modelu.

Należy jednak pamiętać, że w pierwszej metodzie instrukcja zlicza wszystkie wykryte klasy obiektów, a w drugiej wyłącznie małe i duże pojazdy. Porównanie ma zatem charakter orientacyjny. Sama liczba wykryć nie pozwala również określić dokładności modelu, ponieważ część wyników może być błędna.

## 6. Wnioski

Ćwiczenie pozwoliło zapoznać się z wykorzystaniem sztucznej inteligencji w analizie danych geoprzestrzennych. Model YOLO umożliwia automatyczne wykrywanie pojazdów na zdjęciach lotniczych, a podział obrazu na kafelki ogranicza problem utraty szczegółów podczas zmniejszania obrazu.

Zastosowanie Streamlit pozwala na obsługę aplikacji bezpośrednio w przeglądarce. Interaktywny podgląd, regulowany próg pewności i tabela współrzędnych ułatwiają analizę wykrytych pojazdów. Rozwiązanie może znaleźć zastosowanie m.in. w analizie zajętości parkingów i zagospodarowania przestrzennego.

## 7. Źródło

Instrukcja laboratoryjna „Simple Cars Detector – wykrywanie samochodów na ortofotomapie”, etapy B1–B4.
