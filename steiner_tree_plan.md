# Plan implementacji algorytmu drzewa Steinera (n ≤ 7)

## Kontekst problemu

**Euclidean Steiner Tree Problem**: Dla n miast w płaszczyźnie znaleźć zbiór odcinków o minimalnej sumarycznej długości, który łączy wszystkie miasta. Wolno dodawać dodatkowe punkty ("punkty Steinera"), w których zawsze spotykają się dokładnie 3 drogi pod kątami 120°. Dla n miast jest co najwyżej n−2 punktów Steinera.

**Wybrana metoda**: Enumeracja topologii + optymalizacja ciągła (Melzak-inspired hybrid). Dla n ≤ 7 jest to wykonalne i daje wynik dokładny (globalnie optymalny). Metoda działa w dwóch fazach: (1) wygeneruj wszystkie możliwe topologie drzewa Steinera, (2) dla każdej topologii znajdź optymalne pozycje punktów Steinera przez optymalizację numeryczną, (3) wybierz topologię o najmniejszej sumarycznej długości.

---

## CZĘŚĆ 1: Algorytm optymalizacyjny

### Instrukcja dla Claude Code

> Stwórz projekt Pythona `steiner_tree/` z algorytmem rozwiązującym Euclidean Steiner Minimum Tree dla n ≤ 7 miast. Poniżej krok po kroku.

---

### Krok 1: Struktura projektu

```
steiner_tree/
├── steiner/
│   ├── __init__.py
│   ├── topology.py        # generowanie topologii (full Steiner topologies)
│   ├── optimizer.py        # optymalizacja pozycji punktów Steinera
│   ├── geometry.py         # funkcje geometryczne (odległości, kąty, punkt Fermata)
│   ├── solver.py           # główny solver łączący topology + optimizer
│   └── types.py            # dataclasses: City, SteinerPoint, Edge, SteinerTree
├── tests/
│   ├── test_square.py      # test: 4 miasta w kwadracie → wynik 1+√3 ≈ 2.732
│   ├── test_triangle.py    # test: 3 miasta w trójkącie równobocznym
│   └── test_known.py       # inne znane rozwiązania
├── examples/
│   └── demo.py             # przykłady użycia
├── requirements.txt        # numpy, scipy
└── README.md
```

---

### Krok 2: Typy danych (`types.py`)

Zdefiniuj następujące dataclasses:

```python
@dataclass
class Point:
    x: float
    y: float

@dataclass  
class Edge:
    start_idx: int   # indeks w liście wszystkich punktów (miasta + Steiner)
    end_idx: int

@dataclass
class SteinerTopology:
    """Opisuje strukturę połączeń (bez współrzędnych punktów Steinera)."""
    n_terminals: int           # liczba miast
    n_steiner_points: int      # liczba punktów Steinera (0 do n-2)
    edges: list[tuple[int, int]]  # lista krawędzi jako pary indeksów
    # indeksy 0..n-1 = miasta (terminale), n..n+s-1 = punkty Steinera

@dataclass
class SteinerTree:
    """Wynik: topologia + zoptymalizowane współrzędne."""
    terminals: list[Point]         # współrzędne miast (dane wejściowe)
    steiner_points: list[Point]    # zoptymalizowane współrzędne punktów Steinera
    edges: list[tuple[int, int]]   # krawędzie
    total_length: float            # sumaryczna długość
```

---

### Krok 3: Funkcje geometryczne (`geometry.py`)

Zaimplementuj:

1. **`distance(p1: Point, p2: Point) -> float`** — odległość euklidesowa.

2. **`total_tree_length(all_points: list[Point], edges: list[tuple[int, int]]) -> float`** — suma długości wszystkich krawędzi.

3. **`fermat_point(a: Point, b: Point, c: Point) -> Point`** — punkt Fermata trójkąta (punkt minimalizujący sumę odległości do 3 wierzchołków). Jeśli któryś kąt trójkąta ≥ 120°, punkt Fermata to ten wierzchołek. W przeciwnym razie konstruujemy go geometrycznie (trójkąt równoboczny na każdym boku → przecięcie okręgów opisanych).

4. **`angle_at_point(center: Point, p1: Point, p2: Point) -> float`** — kąt w radianach w punkcie `center` między odcinkami do `p1` i `p2`. Przydatne do weryfikacji warunku 120°.

---

### Krok 4: Generowanie topologii (`topology.py`)

To jest najtrudniejsza i najważniejsza część. Dla n terminali (miast), pełne drzewo Steinera (full Steiner topology) to drzewo, w którym:
- Każdy terminal (miasto) ma stopień 1 (jest liściem)
- Każdy punkt Steinera ma stopień dokładnie 3
- Jest dokładnie n−2 punktów Steinera (dla pełnego drzewa)

Ale rozwiązanie optymalne **nie musi** używać n−2 punktów Steinera — może używać mniej (0, 1, ..., n−2). Dlatego trzeba sprawdzić topologie z różną liczbą punktów Steinera.

**Algorytm generowania pełnych topologii Steinera (s = n−2 punktów Steinera):**

Użyj rekurencyjnego algorytmu opartego na dodawaniu kolejnych terminali:
1. Zacznij od drzewa z 3 terminalami i 1 punktem Steinera (jedyna topologia).
2. Aby dodać (k+1)-szy terminal, weź każdą topologię dla k terminali i:
   - Dla każdej istniejącej krawędzi: "rozbij" ją, wstawiając nowy punkt Steinera w środek, i podłącz nowy terminal do tego punktu Steinera.
3. Usuń duplikaty (izomorficzne topologie).

**Dla topologii z mniej niż n−2 punktami Steinera (degenerowane):**

Generuj je z pełnych topologii, "zwijając" (collapsing) punkty Steinera — gdy punkt Steinera zbiega się z terminalem lub innym punktem Steinera. W praktyce optymalizator ciągły sam to odkryje (punkt Steinera przesunie się na pozycję terminala), więc wystarczy:
- Wygenerować pełne topologie (n−2 punktów Steinera)
- Dodać MST (Minimum Spanning Tree) jako fallback (0 punktów Steinera)
- Opcjonalnie: generować topologie z s = 1, 2, ..., n−3 punktami Steinera

**Liczba pełnych topologii** rośnie szybko, ale dla n ≤ 7 jest wykonalna:
| n | Liczba pełnych topologii |
|---|--------------------------|
| 3 | 1                        |
| 4 | 3                        |
| 5 | 15                       |
| 6 | 105                      |
| 7 | 945                      |

Zaimplementuj funkcję:
```python
def generate_full_topologies(n: int) -> list[SteinerTopology]
```

Zaimplementuj też:
```python
def minimum_spanning_tree(points: list[Point]) -> list[tuple[int, int]]
```
(jako baseline — algorytm Kruskala lub Prima).

---

### Krok 5: Optymalizacja pozycji punktów Steinera (`optimizer.py`)

Dla każdej topologii mamy ustaloną strukturę połączeń (krawędzie), ale nie znamy współrzędnych punktów Steinera. Optymalizujemy je.

**Zmienne decyzyjne**: współrzędne punktów Steinera — wektor o długości 2s, gdzie s = liczba punktów Steinera: `[x_s0, y_s0, x_s1, y_s1, ...]`.

**Funkcja celu**: `total_tree_length(all_points, edges)` — suma długości krawędzi.

**Metoda optymalizacji — dwuetapowa:**

1. **Iteracyjne przybliżenie (Fermat point iteration)**:
   - Dla każdego punktu Steinera: jego 3 sąsiadów definiuje trójkąt. Przesuń punkt Steinera do punktu Fermata tego trójkąta.
   - Powtarzaj aż do zbieżności (zmiana pozycji < epsilon).
   - To jest szybkie i zwykle daje dobre przybliżenie.

2. **Doprecyzowanie przez `scipy.optimize.minimize`**:
   - Metoda: `L-BFGS-B` (gradient-based, szybka)
   - Punkt startowy: wynik z kroku 1
   - Gradient: obliczany analitycznie (pochodna sumy odległości po współrzędnych punktów Steinera) lub numerycznie.

**Multi-start**: Dla każdej topologii uruchom optymalizację z kilku losowych punktów startowych (np. 5–10), plus z inicjalizacji Fermata. Weź najlepszy wynik.

**Odrzucanie zdegenerowanych rozwiązań**: Po optymalizacji sprawdź:
- Czy jakikolwiek punkt Steinera nakłada się z terminalem? → ta topologia degeneruje do mniejszej
- Czy krawędź ma długość ~0? → topologia degeneruje
- Czy kąty w punktach Steinera to ~120°? → weryfikacja poprawności

Zaimplementuj:
```python
def optimize_topology(
    terminals: list[Point], 
    topology: SteinerTopology,
    n_restarts: int = 10
) -> SteinerTree | None  # None jeśli topologia jest infeasible
```

---

### Krok 6: Solver (`solver.py`)

Główna funkcja łącząca wszystko:

```python
def solve_steiner_tree(cities: list[tuple[float, float]]) -> SteinerTree:
    """
    Znajdź minimalne drzewo Steinera dla podanych miast.
    
    Algorytm:
    1. Oblicz MST jako upper bound
    2. Wygeneruj wszystkie pełne topologie Steinera
    3. Dla każdej topologii: zoptymalizuj pozycje punktów Steinera
    4. Zwróć rozwiązanie o najmniejszej sumarycznej długości
    """
```

**Kluczowe szczegóły implementacyjne:**

- Użyj `concurrent.futures.ProcessPoolExecutor` do równoległej optymalizacji topologii (dla n=7 jest 945 topologii — warto zrównoleglić).
- Loguj postęp: `f"Topology {i}/{total}: length = {length:.4f}"`
- Zapamiętaj top-3 najlepsze rozwiązania (do wizualizacji porównawczej).

---

### Krok 7: Testy (`tests/`)

Zaimplementuj testy weryfikujące znane rozwiązania:

1. **3 miasta — trójkąt równoboczny** (bok = 1):
   - Optymalna długość = √3 ≈ 1.732
   - 1 punkt Steinera w centroidzie

2. **4 miasta — kwadrat jednostkowy** (jak w filmie):
   - Optymalna długość = 1 + √3 ≈ 2.732
   - 2 punkty Steinera
   - Kąty w punktach Steinera = 120°

3. **3 miasta — trójkąt z kątem ≥ 120°**:
   - Punkt Steinera powinien degenerować do wierzchołka z dużym kątem
   - Rozwiązanie = MST z tego wierzchołka

4. **2 miasta**: rozwiązanie = odcinek między nimi

5. **Porównanie z MST**: rozwiązanie Steinera ≤ MST (zawsze)

Tolerancja: `assert abs(result.total_length - expected) < 0.01`

---

### Krok 8: Gradient analityczny (opcjonalny, ale przyspieszający)

Gradient sumarycznej długości po współrzędnej x punktu Steinera s_k:

```
∂L/∂x_k = Σ_{j ∈ sąsiedzi(k)} (x_k - x_j) / ||s_k - p_j||
```

Analogicznie dla y. Zaimplementuj w `geometry.py` i przekaż do `scipy.optimize.minimize` jako `jac=`.

---

## CZĘŚĆ 2: Interfejs graficzny (UI / Wizualizacja)

### Instrukcja dla Claude Code

> Stwórz interaktywną aplikację webową (Streamlit lub standalone HTML/JS) do wizualizacji algorytmu drzewa Steinera. Użytkownik klika na canvas, żeby postawić miasta, naciska "Solve", i widzi animację/wynik optymalizacji.

---

### Krok 1: Wybór technologii

**Opcja A — Streamlit + Plotly** (rekomendowana, spójna z Twoim stackiem):
- `streamlit` jako framework
- `plotly` do interaktywnego wykresu
- Backend: bezpośrednie wywołanie `solve_steiner_tree()`

**Opcja B — standalone HTML/JS/Canvas** (lżejsza, bardziej responsywna):
- HTML5 Canvas do rysowania
- JavaScript do interakcji (klikanie miast)
- Python backend przez FastAPI/Flask (opcjonalnie — lub cała logika w JS)

Wybierz Streamlit + Plotly.

---

### Krok 2: Layout aplikacji

```
┌─────────────────────────────────────────────────────┐
│  🌳 Steiner Tree Solver                             │
├──────────────────────┬──────────────────────────────┤
│                      │  Parametry:                  │
│                      │  • n miast: [slider 3-7]     │
│    CANVAS            │  • Preset: [dropdown]        │
│    (Plotly scatter)   │    - Kwadrat                 │
│                      │    - Trójkąt równoboczny     │
│    klikaj żeby       │    - Pentagon                 │
│    postawić miasta   │    - Losowe                  │
│                      │  • [Solve] [Clear] [Reset]   │
│                      │                              │
├──────────────────────┴──────────────────────────────┤
│  Wyniki:                                            │
│  • Długość drzewa Steinera: 2.732                   │
│  • Długość MST (porównanie): 3.000                  │
│  • Oszczędność: 8.9%                                │
│  • Liczba punktów Steinera: 2                        │
│  • Kąty w punktach Steinera: [120°, 120°]           │
│  • Czas obliczeń: 0.34s                             │
├─────────────────────────────────────────────────────┤
│  Porównanie metod (opcjonalne):                     │
│  ┌──────────┬───────────┬────────────┐              │
│  │ Metoda   │ Długość   │ Wizualizacja│             │
│  │ Steiner  │ 2.732     │  [mini-plot]│             │
│  │ MST      │ 3.000     │  [mini-plot]│             │
│  │ Cross    │ 2.828     │  [mini-plot]│             │
│  └──────────┴───────────┴────────────┘              │
└─────────────────────────────────────────────────────┘
```

---

### Krok 3: Wizualizacja wykresu (Plotly)

Na wykresie powinny być widoczne:

1. **Miasta (terminale)**: duże czerwone kropki z labelami (A, B, C, ...)
2. **Punkty Steinera**: mniejsze niebieskie kropki z labelami (S1, S2, ...)
3. **Drogi (krawędzie)**: linie łączące punkty
   - Drogi Steinera: grube ciemnozielone linie
   - MST (do porównania): cienkie szare przerywane linie
4. **Kąty**: małe łuki w punktach Steinera pokazujące kąt 120°
5. **Etykiety długości**: na każdej krawędzi pokaż jej długość

Parametry wykresu:
- Osie X, Y z równą skalą (`scaleanchor`)
- Grid w tle
- Hover info na punktach i krawędziach

---

### Krok 4: Interaktywność

1. **Klikanie na canvas** → dodaje miasto (max 7)
2. **Presety** → wstępnie zdefiniowane układy miast:
   - Kwadrat jednostkowy (4 miasta)
   - Trójkąt równoboczny (3 miasta)
   - Regularny pentagon (5 miast)
   - Regularny hexagon (6 miast)
   - Losowe (n miast w [0,1]×[0,1])
3. **Przycisk "Solve"** → uruchamia algorytm, wyświetla spinner, potem rysuje wynik
4. **Przycisk "Clear"** → czyści canvas
5. **Toggle "Pokaż MST"** → nakłada MST na wykres do porównania

---

### Krok 5: Animacja procesu optymalizacji (opcjonalna, ale efektowna)

Zapisz historię optymalizacji (pozycje punktów Steinera w kolejnych iteracjach) i odtwórz ją jako animację Plotly (`frames`):
- Punkty Steinera przesuwają się z pozycji losowych do optymalnych
- Krawędzie "kurczą się" do minimum
- Slider na dole do przewijania iteracji

---

### Krok 6: Panel wyników

Pod wykresem wyświetl:
- **Tabelkę porównawczą**: Steiner vs MST vs naive rozwiązania
- **Metryki**: sumaryczna długość, oszczędność procentowa, liczba punktów Steinera
- **Walidacja**: kąty w każdym punkcie Steinera (powinny być ≈120°)
- **Czas obliczeń** i liczba sprawdzonych topologii

---

### Krok 7: Uruchomienie

```bash
# Instalacja
pip install numpy scipy plotly streamlit

# Uruchomienie
streamlit run app.py
```

---

## Podsumowanie kolejności prac

| Etap | Co | Priorytet |
|------|-----|-----------|
| 1 | `types.py` — dataclasses | ⭐⭐⭐ |
| 2 | `geometry.py` — odległości, Fermat point | ⭐⭐⭐ |
| 3 | `topology.py` — generowanie topologii | ⭐⭐⭐ |
| 4 | `optimizer.py` — scipy + Fermat iteration | ⭐⭐⭐ |
| 5 | `solver.py` — łączy wszystko | ⭐⭐⭐ |
| 6 | `tests/` — weryfikacja na znanych rozwiązaniach | ⭐⭐⭐ |
| 7 | Streamlit UI — canvas + wyniki | ⭐⭐ |
| 8 | Animacja optymalizacji | ⭐ |
| 9 | Porównanie wielu metod | ⭐ |

---

## Uwagi techniczne

- **Numeryczna stabilność**: gdy krawędź ma długość → 0, gradient eksploduje. Dodaj `epsilon = 1e-10` do mianownika w obliczeniach gradientu.
- **Symetria**: wiele topologii daje ten sam wynik po uwzględnieniu symetrii miast. Dla przyspieszenia można deduplikować, ale dla n ≤ 7 nie jest to konieczne.
- **Warunek stopu Fermat iteration**: `max(|Δposition|) < 1e-8` lub max 1000 iteracji.
- **MST jako upper bound**: wynik Steinera jest zawsze ≤ MST, i ≥ MST × (√3/2) ≈ 0.866 × MST (twierdzenie o stosunku Steinera).
