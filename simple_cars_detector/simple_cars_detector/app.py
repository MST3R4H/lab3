"""GeoParking – panel analizy pojazdów na zdjęciach lotniczych."""

import base64
import hashlib
import io
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from rasterio.io import MemoryFile
from ultralytics import YOLO

MODEL = 'yolo11n-obb.pt'
CLASSES = {'small vehicle': 'Mały pojazd', 'large vehicle': 'Duży pojazd'}
COLORS = {'Mały pojazd': '#36e3db', 'Duży pojazd': '#ff9e48'}
LOW_CONF = 0.10
PREVIEW_SIZE = 3000


@dataclass(frozen=True)
class Window:
    x: int
    y: int
    right: int
    bottom: int
    core: tuple

    def owns(self, x, y):
        left, top, right, bottom = self.core
        return left <= x < right and top <= y < bottom


@dataclass
class Vehicle:
    kind: str
    confidence: float
    polygon: np.ndarray

    @property
    def center(self):
        return self.polygon.mean(axis=0, dtype=np.float64)


def axis_windows(length, size, overlap):
    """Przedziały obrazu i rozłączne obszary odpowiedzialności za detekcje."""
    if length <= 0 or not 0 <= overlap < size:
        raise ValueError('Nieprawidłowe wymiary lub zakładka.')
    starts = list(range(0, max(length - overlap, 1), size - overlap))
    ends = [min(start + size, length) for start in starts]
    cuts = [0] + [(ends[i] + starts[i + 1]) / 2 for i in range(len(starts) - 1)] + [length]
    return [(start, end, cuts[i], cuts[i + 1]) for i, (start, end) in enumerate(zip(starts, ends))]


def make_windows(width, height, size, overlap):
    return [Window(x, y, r, b, (cl, ct, cr, cb))
            for y, b, ct, cb in axis_windows(height, size, overlap)
            for x, r, cl, cr in axis_windows(width, size, overlap)]


def stretch_rgb(data):
    if data.dtype == np.uint8:
        return data
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [2, 98])
    if hi <= lo:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (data.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(np.nan_to_num(scaled, nan=0.0), 0, 1) * 255).astype(np.uint8)


@st.cache_data(show_spinner='Odczyt materiału źródłowego…', max_entries=2)
def load_raster(raw, extension):
    if extension in ('tif', 'tiff'):
        with MemoryFile(raw) as memory, memory.open() as src:
            bands = src.read(list(range(1, min(3, src.count) + 1)))
            info = dict(width=src.width, height=src.height, count=src.count,
                        dtype=src.dtypes[0], crs=str(src.crs) if src.crs else None,
                        resolution=src.res if src.crs else None,
                        transform=src.transform if src.crs else None)
        if len(bands) < 3:
            bands = np.concatenate((bands, np.repeat(bands[-1:], 3 - len(bands), axis=0)))
        rgb = np.ascontiguousarray(stretch_rgb(bands).transpose(1, 2, 0))
    else:
        with Image.open(io.BytesIO(raw)) as picture:
            rgb = np.array(picture.convert('RGB'))
        info = dict(width=rgb.shape[1], height=rgb.shape[0], count=3,
                    dtype=str(rgb.dtype), crs=None, resolution=None, transform=None)
    return rgb, info


@st.cache_resource(show_spinner='Przygotowanie modelu YOLO…')
def get_detector():
    return YOLO(MODEL)


def collect_vehicles(result, window):
    if result.obb is None:
        return []
    obb = result.obb
    accepted = []
    for points, cls, confidence in zip(obb.xyxyxyxy.cpu().numpy(),
                                       obb.cls.tolist(), obb.conf.tolist()):
        kind = CLASSES.get(result.names[int(cls)])
        if kind is None:
            continue
        polygon = np.asarray(points, dtype=np.float64) + (window.x, window.y)
        x, y = polygon.mean(axis=0)
        if window.owns(x, y):
            accepted.append(Vehicle(kind, float(confidence), polygon))
    return accepted


def analyse(rgb, windows, size, batch_size, on_progress):
    """Wysyła grupy kafelków do modelu, a nie osobne wywołanie dla każdego."""
    model = get_detector()
    vehicles = []
    for offset in range(0, len(windows), batch_size):
        group = windows[offset:offset + batch_size]
        inputs = [np.ascontiguousarray(rgb[w.y:w.bottom, w.x:w.right, ::-1]) for w in group]
        predictions = model.predict(source=inputs, imgsz=size, conf=LOW_CONF,
                                    agnostic_nms=True, verbose=False)
        if len(predictions) != len(group):
            raise RuntimeError('Model zwrócił niepełną partię wyników.')
        for window, prediction in zip(group, predictions):
            vehicles.extend(collect_vehicles(prediction, window))
        on_progress(offset + len(group), len(windows), len(vehicles))
    return vehicles


@st.cache_data(show_spinner=False, max_entries=2)
def preview_uri(rgb):
    picture = Image.fromarray(rgb)
    picture.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
    buf = io.BytesIO()
    picture.save(buf, format='JPEG', quality=88)
    return ('data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode(),
            rgb.shape[1] / picture.width, rgb.shape[0] / picture.height)


def map_figure(rgb, vehicles, show_boxes, show_grid, windows, revision):
    uri, dx, dy = preview_uri(rgb)
    fig = go.Figure(go.Image(source=uri, dx=dx, dy=dy, x0=dx/2, y0=dy/2, hoverinfo='skip'))
    if show_grid:
        xs, ys = [], []
        for w in windows:
            l, t, r, b = w.core
            xs.extend([l, r, r, l, l, None])
            ys.extend([t, t, b, b, t, None])
        fig.add_scatter(x=xs, y=ys, mode='lines', line=dict(color='#e5e7eb', width=1, dash='dot'),
                        opacity=0.65, hoverinfo='skip', showlegend=False)
    if show_boxes:
        for kind, color in COLORS.items():
            selected = [v for v in vehicles if v.kind == kind]
            if not selected:
                continue
            xs, ys = [], []
            for v in selected:
                closed = np.vstack((v.polygon, v.polygon[0]))
                xs.extend([*closed[:, 0], None])
                ys.extend([*closed[:, 1], None])
            fig.add_scatter(x=xs, y=ys, mode='lines', name=kind,
                            line=dict(color=color, width=2), hoverinfo='skip')
            centers = np.array([v.center for v in selected])
            fig.add_scatter(x=centers[:, 0].tolist(), y=centers[:, 1].tolist(), mode='markers',
                            marker=dict(size=10, color=color, opacity=0.01), showlegend=False,
                            customdata=[[v.kind, v.confidence] for v in selected],
                            hovertemplate='%{customdata[0]}<br>Pewność: %{customdata[1]:.0%}<extra></extra>')
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=6, b=0), dragmode='pan',
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#111827', uirevision=revision,
                      legend=dict(orientation='h', yanchor='bottom', y=1.01, x=0))
    fig.update_xaxes(visible=False, range=[0, rgb.shape[1]])
    fig.update_yaxes(visible=False, range=[rgb.shape[0], 0], scaleanchor='x', scaleratio=1)
    return fig


def vehicle_table(vehicles, transform):
    rows = []
    for number, v in enumerate(vehicles, 1):
        x, y = v.center
        row = {'ID': number, 'Typ': v.kind, 'Pewność': round(v.confidence, 4),
               'Kolumna [px]': round(x, 1), 'Wiersz [px]': round(y, 1)}
        if transform is not None:
            easting, northing = transform * (float(x), float(y))
            row.update({'X mapy': round(easting, 2), 'Y mapy': round(northing, 2)})
        rows.append(row)
    columns = ['ID', 'Typ', 'Pewność', 'Kolumna [px]', 'Wiersz [px]']
    if transform is not None:
        columns += ['X mapy', 'Y mapy']
    return pd.DataFrame(rows, columns=columns)


def draw_statistics(table):
    left, right = st.columns(2)
    counts = table['Typ'].value_counts().reindex(list(COLORS), fill_value=0)
    with left:
        fig = go.Figure(go.Bar(x=counts.index.tolist(), y=counts.tolist(),
                              marker_color=list(COLORS.values()), text=counts.tolist(), textposition='auto'))
        fig.update_layout(title='Struktura pojazdów', height=310, margin=dict(l=20,r=20,t=55,b=20), yaxis_title='Liczba')
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Histogram(x=table['Pewność'].tolist(), xbins=dict(start=0,end=1,size=.1),
                                    marker_color='#269eab'))
        fig.update_layout(title='Rozkład pewności detekcji', height=310, margin=dict(l=20,r=20,t=55,b=20),
                          xaxis=dict(range=[0,1],tickformat='.0%'), yaxis_title='Liczba')
        st.plotly_chart(fig, use_container_width=True)


def show_metadata(info, filename):
    st.markdown('#### Materiał źródłowy')
    fields = {'Plik': filename, 'Wymiary': f"{info['width']} × {info['height']} px",
              'Pasma': info['count'], 'Typ danych': info['dtype'], 'CRS': info['crs'] or 'brak'}
    if info['resolution']:
        x, y = info['resolution']
        fields['Rozmiar piksela (jednostki CRS)'] = f'{x:.4g} × {y:.4g}'
    if info['transform'] is not None:
        t = info['transform']
        for label, p in [('Lewy górny', (0,0)), ('Prawy górny', (info['width'],0)),
                         ('Lewy dolny', (0,info['height'])), ('Prawy dolny', (info['width'],info['height']))]:
            x, y = t * p
            fields[label] = f'{x:.2f}, {y:.2f}'
    st.table(pd.DataFrame(list(fields.items()), columns=['Parametr', 'Wartość']).astype(str))


def main():
    st.set_page_config(page_title='GeoParking | Simple Cars Detector', layout='wide')
    st.markdown('''<style>
    .block-container {padding-top:2rem; max-width:1600px;}
    div[data-testid="stMetric"] {border:1px solid rgba(120,130,140,.28); border-radius:10px; padding:14px;}
    </style>''', unsafe_allow_html=True)
    st.caption('GEOPARKING / LABORATORIUM GIS')
    st.title('Inwentaryzacja pojazdów z powietrza')
    st.caption('Simple Cars Detector · GeoTIFF / JPG / PNG · YOLO11 OBB')
    with st.sidebar:
        st.header('Konfiguracja analizy')
        upload = st.file_uploader('Materiał do analizy', type=['tif','tiff','jpg','jpeg','png'])
        st.markdown('#### Parametry modelu')
        size = st.selectbox('Bok kafelka [px]', [640, 1024, 1280], index=1)
        overlap = st.selectbox('Zakładka [px]', [64,128,256], index=1)
        batch_size = st.selectbox('Kafelki w jednej partii', [1,2,4], index=0,
                                  help='Większa partia może przyspieszyć analizę, ale wymaga więcej pamięci.')
        run = st.button('Rozpocznij skanowanie', type='primary', disabled=upload is None, use_container_width=True)
        st.divider()
        st.markdown('#### Filtry wyników')
        threshold = st.slider('Minimalna pewność', LOW_CONF, .95, .25, .05)
        classes = st.multiselect('Typ pojazdu', list(COLORS), default=list(COLORS))
        show_boxes = st.checkbox('Obrysy pojazdów', value=True)
        show_grid = st.checkbox('Siatka obszarów analizy', value=False)
    if upload is None:
        st.info('Wybierz ortofotomapę w panelu po lewej stronie. Następnie rozpocznij skanowanie.')
        st.markdown('**Przebieg pracy:** wczytanie rastra → podział na kafelki → detekcja → analiza i eksport CSV.')
        return
    raw = upload.getvalue()
    extension = upload.name.rsplit('.',1)[-1].lower()
    key = (hashlib.sha256(raw).hexdigest(), extension, size, overlap)
    if st.session_state.get('scan_key') != key:
        st.session_state['scan_key'] = key
        st.session_state['scan_result'] = None
    try:
        rgb, info = load_raster(raw, extension)
    except Exception as exc:
        st.error(f'Nie udało się otworzyć obrazu: {exc}')
        return
    windows = make_windows(info['width'], info['height'], size, overlap)
    if run:
        progress = st.progress(0.0, text='Inicjalizacja analizy…')
        started = perf_counter()
        try:
            found = analyse(rgb, windows, size, batch_size,
                            lambda done, total, count: progress.progress(done/total,
                            text=f'Przetworzono {done}/{total} kafelków · wykrycia: {count}'))
            st.session_state['scan_result'] = (found, perf_counter() - started)
            progress.empty()
            st.success('Skanowanie zakończone.')
        except Exception as exc:
            progress.empty()
            st.error(f'Analiza nie powiodła się: {exc}. Spróbuj zmniejszyć rozmiar partii.')
    result = st.session_state.get('scan_result')
    selected = [] if result is None else [v for v in result[0] if v.kind in classes and v.confidence >= threshold]
    metrics = st.columns(4)
    metrics[0].metric('Wykrycia po filtracji', '—' if result is None else len(selected))
    metrics[1].metric('Małe / duże', '—' if result is None else f"{sum(v.kind == 'Mały pojazd' for v in selected)} / {sum(v.kind == 'Duży pojazd' for v in selected)}")
    metrics[2].metric('Kafelki', len(windows))
    metrics[3].metric('Czas analizy', '—' if result is None else f'{result[1]:.1f} s')
    if result is not None:
        st.caption(f'Wyniki przed filtracją: {len(result[0])}. Zmiana filtrów nie uruchamia modelu ponownie.')
    map_tab, stats_tab, data_tab = st.tabs(['Mapa detekcji', 'Statystyki', 'Dane i eksport'])
    with map_tab:
        st.caption('Przewijanie: zoom · przeciąganie: przesunięcie · podwójne kliknięcie: reset widoku')
        st.plotly_chart(map_figure(rgb, selected, show_boxes, show_grid, windows, str(key)),
                        config={'scrollZoom':True,'displaylogo':False}, use_container_width=True)
        st.caption('Podgląd może być zmniejszony. Model analizuje oryginalne piksele w kafelkach.')
    table = vehicle_table(selected, info['transform'])
    with stats_tab:
        if result is None:
            st.info('Statystyki pojawią się po skanowaniu.')
        else:
            draw_statistics(table)
    with data_tab:
        show_metadata(info, upload.name)
        if result is not None:
            st.markdown('#### Rejestr detekcji')
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button('Eksportuj widoczne wyniki do CSV', table.to_csv(index=False).encode('utf-8-sig'),
                               file_name='geoparking_wyniki.csv', mime='text/csv')


if __name__ == '__main__':
    main()
