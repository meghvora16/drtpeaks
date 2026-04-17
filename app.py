import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyimpspec as pyi
from scipy.optimize import curve_fit
from numpy import trapezoid as trapz_fn
import io
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="DRT Peak Extractor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:wght@400;700&display=swap');
:root{
    --bg:#0a0e1a; --surf:#111827; --surf2:#1c2537; --bdr:#2a3a54;
    --acc:#00d4ff; --txt:#e2e8f0; --mut:#64748b;
}
html,body,[data-testid="stAppViewContainer"]{
    background:var(--bg)!important; color:var(--txt)!important;
    font-family:'Space Mono',monospace;
}
[data-testid="stSidebar"]{background:var(--surf)!important; border-right:1px solid var(--bdr);}
h1,h2,h3{font-family:'Syne',sans-serif!important;}
.stButton>button{
    background:linear-gradient(135deg,#00d4ff,#0099cc)!important;
    color:#0a0e1a!important; font-family:'Syne',sans-serif!important;
    font-weight:700!important; border:none!important; border-radius:6px!important;
    padding:0.55rem 1.2rem!important; letter-spacing:0.04em!important;
}
.stButton>button:hover{box-shadow:0 4px 18px rgba(0,212,255,0.4)!important;}
.card{background:var(--surf2);border:1px solid var(--bdr);border-radius:10px;padding:1.1rem 1.3rem;margin-bottom:0.7rem;}
.lbl{font-size:0.70rem;color:var(--mut);text-transform:uppercase;letter-spacing:0.1em;}
.val{font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:800;color:var(--acc);}
.sub{font-size:0.70rem;color:var(--mut);margin-top:0.1rem;}
.sh{font-family:'Syne',sans-serif;font-size:1.05rem;font-weight:700;color:var(--acc);
    text-transform:uppercase;letter-spacing:0.12em;border-bottom:1px solid var(--bdr);
    padding-bottom:0.4rem;margin:1.4rem 0 0.9rem 0;}
.ib{background:rgba(0,212,255,0.07);border-left:3px solid #00d4ff;
    padding:0.7rem 1rem;border-radius:0 8px 8px 0;margin:0.6rem 0;font-size:0.83rem;}
.wb{background:rgba(245,158,11,0.07);border-left:3px solid #f59e0b;
    padding:0.7rem 1rem;border-radius:0 8px 8px 0;margin:0.6rem 0;font-size:0.83rem;}
.proc-chip{display:inline-block;padding:0.3rem 0.8rem;border-radius:16px;
    font-size:0.75rem;font-weight:700;margin:0.2rem;border:1px solid;}
</style>
""", unsafe_allow_html=True)

# ── Plot base theme ────────────────────────────────────────────
_BG  = '#111827'
_AX  = dict(gridcolor='#1c2537', linecolor='#2a3a54', zerolinecolor='#2a3a54')
_LG  = dict(bgcolor='#1c2537', bordercolor='#2a3a54', borderwidth=1)
_FNT = dict(family='Space Mono', color='#e2e8f0', size=11)
_MRG = dict(l=60, r=40, t=50, b=50)

def _lo(title='', h=480, xkw=None, ykw=None, **kw):
    return dict(paper_bgcolor=_BG, plot_bgcolor=_BG, font=_FNT,
                margin=_MRG, legend=_LG, title=title, height=h,
                xaxis={**_AX, **(xkw or {})},
                yaxis={**_AX, **(ykw or {})}, **kw)

def hex_rgba(col, a=0.15):
    h = col.lstrip('#')
    r,g,b = int(h[:2],16),int(h[2:4],16),int(h[4:6],16)
    return f'rgba({r},{g},{b},{a})'

# ── Domain helpers ─────────────────────────────────────────────
PT_COLORS = {
    1:'#ef4444',2:'#f97316',3:'#3b82f6',4:'#2563eb',5:'#22c55e',
    6:'#16a34a',7:'#a855f7',8:'#7c3aed',9:'#f59e0b',10:'#d97706',
}

def load_eis(f):
    df = pd.read_excel(f, header=0)
    df.columns = ['Index','Freq','Zreal','Zimag','Zmod','Phase','Time']
    return df

def run_drt(df, method='tr-nnls'):
    pdf = pd.DataFrame({
        'frequency': df['Freq'].values,
        "z'":        df['Zreal'].values,
        "-z''":      df['Zimag'].values,
    })
    ds  = pyi.dataframe_to_data_sets(pdf, path='eis', label='EIS')[0]
    drt = pyi.calculate_drt(ds, method=method)
    return ds, drt

def get_rs_rp(df):
    hf = df['Freq'] == 100000
    lf = df['Freq'] == 0.1
    rs = float(df.loc[hf,'Zreal'].values[0]) if hf.any() else float(df.iloc[0]['Zreal'])
    rp = float(df.loc[lf,'Zreal'].values[0]) - rs if lf.any() else float(df.iloc[-1]['Zreal']) - rs
    return rs, rp

def extract_peaks_in_window(drt, tau_lo, tau_hi):
    """
    Find all DRT peaks within [tau_lo, tau_hi].
    For each peak, integrate area → R_k, compute C_k = tau/R,
    fit Gaussian → sigma → alpha.
    Returns list of dicts, one per peak found in window.
    """
    taus        = drt.get_time_constants()
    gammas      = drt.get_gammas()
    log_t       = np.log(taus)
    peak_taus, peak_gammas = drt.get_peaks()

    # Filter peaks inside window
    in_win = [(pt, pg) for pt,pg in zip(peak_taus, peak_gammas)
              if tau_lo <= pt <= tau_hi]

    results = []
    for pk_rank, (pt_tau, pt_gam) in enumerate(sorted(in_win, key=lambda x: x[0])):
        peak_idx = int(np.argmin(np.abs(taus - pt_tau)))

        # Valley-walk LEFT
        left = peak_idx
        while left > 0 and gammas[left-1] <= gammas[left]:
            left -= 1
        # Valley-walk RIGHT
        right = peak_idx
        while right < len(gammas)-1 and gammas[right+1] <= gammas[right]:
            right += 1

        left  = max(0, left)
        right = min(len(taus)-1, right)

        tau_sl = taus[left:right+1]
        gam_sl = gammas[left:right+1]
        log_sl = log_t[left:right+1]

        if len(tau_sl) < 3:
            w2 = 3
            l2 = max(0, peak_idx-w2); r2 = min(len(taus)-1, peak_idx+w2)
            tau_sl = taus[l2:r2+1]; gam_sl = gammas[l2:r2+1]; log_sl = log_t[l2:r2+1]

        R_k = float(trapz_fn(gam_sl, log_sl))
        R_k = max(R_k, 1.0)
        tau_k = float(pt_tau)
        C_k   = tau_k / R_k

        # Gaussian fit → sigma → alpha
        try:
            log10_sl = np.log10(tau_sl)
            def gauss(x, A, mu, sig):
                return A * np.exp(-0.5*((x-mu)/sig)**2)
            popt, _ = curve_fit(
                gauss, log10_sl, gam_sl,
                p0=[float(pt_gam), np.log10(tau_k), 0.5],
                bounds=([0,-20,0.01],[np.inf,20,5]), maxfev=5000)
            sigma_k = abs(popt[2])
            alpha_k = float(np.clip(1.0 - (2.0*np.log(10)*sigma_k/np.pi), 0.01, 1.0))
        except Exception:
            sigma_k = float('nan')
            alpha_k = float('nan')

        results.append({
            'peak_in_window': pk_rank + 1,
            'tau_k_s':    tau_k,
            'tau_k_ms':   tau_k * 1000,
            'freq_k_hz':  1.0 / tau_k if tau_k > 0 else float('nan'),
            'gamma_k':    float(pt_gam),
            'R_k_Ohm':    R_k,
            'R_k_kOhm':   R_k / 1000,
            'C_k_F':      C_k,
            'C_k_uF':     C_k * 1e6,
            'sigma_k':    sigma_k,
            'alpha_k':    alpha_k,
        })

    return results  # may be 0, 1, or multiple peaks


# ── Session state ──────────────────────────────────────────────
for k, v in [
    ('data', {}),
    ('sname', 'My Sample'),
    ('near', [1,2,9,10]),
    ('processes', [
        {'name':'HF Process',       'tau_lo':1e-6,  'tau_hi':1e-4,  'color':'#00d4ff'},
        {'name':'Outer Oxide',      'tau_lo':1e-4,  'tau_hi':5e-3,  'color':'#22c55e'},
        {'name':'Inner Cr2O3',      'tau_lo':5e-3,  'tau_hi':5e-2,  'color':'#f59e0b'},
        {'name':'Ion Migration',    'tau_lo':5e-2,  'tau_hi':5e-1,  'color':'#a855f7'},
        {'name':'Slow Dissolution', 'tau_lo':5e-1,  'tau_hi':10.0,  'color':'#ef4444'},
    ]),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── SIDEBAR ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="font-family:Syne;font-size:1.4rem;font-weight:800;color:#00d4ff;">'
        '⚡ DRT Peak<br><span style="font-size:0.85rem;color:#64748b;font-weight:400;">'
        'Extractor</span></div>', unsafe_allow_html=True)
    st.markdown('---')

    # ── Sample config
    st.markdown('<div class="sh">Sample</div>', unsafe_allow_html=True)
    st.session_state.sname = st.text_input('Sample name', value=st.session_state.sname)
    treatment = st.selectbox('Treatment',
        ['Laser Cut Only','Brushed + Pickled','B+P + Passivated','As-received','Custom'])
    near_in = st.multiselect('Near laser cut ★', options=list(range(1,11)),
                             default=st.session_state.near)
    st.session_state.near = near_in
    drt_meth = st.selectbox('DRT method', ['tr-nnls','tr-rbf','bht'])

    # ── Upload
    st.markdown('<div class="sh">Upload</div>', unsafe_allow_html=True)
    st.markdown('<div class="ib">One .xlsx per point — eis1.xlsx, eis2.xlsx …</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader('EIS files (.xlsx)', type='xlsx', accept_multiple_files=True)

    if uploaded and st.button('▶  Run DRT Analysis', use_container_width=True):
        prog = st.progress(0); msg = st.empty()
        st.session_state.data = {}
        for i, f in enumerate(uploaded):
            num_str = ''.join(c for c in f.name.replace('.xlsx','') if c.isdigit())
            pnum = int(num_str) if num_str else (i+1)
            msg.markdown(f'<div class="ib">Processing Pt {pnum}…</div>', unsafe_allow_html=True)
            try:
                df = load_eis(f)
                if df['Zreal'].min() < -1000:
                    msg.markdown(f'<div class="wb">Pt {pnum} skipped — bad data</div>',
                                 unsafe_allow_html=True)
                    continue
                ds, drt = run_drt(df, drt_meth)
                rs, rp  = get_rs_rp(df)
                st.session_state.data[pnum] = dict(df=df, ds=ds, drt=drt, rs=rs, rp=rp)
            except Exception as e:
                st.error(f'Pt {pnum}: {e}')
            prog.progress((i+1)/len(uploaded))
        msg.empty(); prog.empty()
        st.success(f'✓ {len(st.session_state.data)} points loaded')

# ── MAIN ───────────────────────────────────────────────────────
data     = st.session_state.data
near_pts = st.session_state.near
procs    = st.session_state.processes

st.markdown(
    f'<div style="display:flex;align-items:baseline;gap:1rem;margin-bottom:0.3rem;">'
    f'<span style="font-family:Syne;font-size:1.9rem;font-weight:800;color:#e2e8f0;">'
    f'{st.session_state.sname}</span>'
    f'<span style="color:#64748b;font-size:0.8rem;">{treatment}</span></div>',
    unsafe_allow_html=True)

if not data:
    for col, (icon, title, desc) in zip(st.columns(3), [
        ('📁','Upload','Load .xlsx EIS files from sidebar'),
        ('⚙️','Define Windows','Set τ windows for each process'),
        ('📊','Extract','Get R_k, C_k, α per peak per process'),
    ]):
        with col:
            st.markdown(
                f'<div class="card" style="text-align:center;padding:2rem;">'
                f'<div style="font-size:2.2rem;margin-bottom:0.7rem;">{icon}</div>'
                f'<div style="font-family:Syne;font-size:1rem;font-weight:700;color:#00d4ff;">'
                f'{title}</div>'
                f'<div style="font-size:0.8rem;color:#64748b;margin-top:0.3rem;">{desc}</div>'
                f'</div>', unsafe_allow_html=True)
    st.stop()

pts = sorted(data.keys())

# ══════════════════════════════════════════════════════════════
# SECTION 1 — DEFINE PROCESS WINDOWS
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="sh">Step 1 — Define Process Windows</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="ib">Set the τ (time constant) range for each electrochemical process. '
    'Peaks falling inside the window will be extracted. '
    'If a point has 2 peaks in one window, you get 2 R/C/α values for that point.</div>',
    unsafe_allow_html=True)

# Show DRT overview first so user can see where peaks are
ref_pt = pts[0]
ref_drt = data[ref_pt]['drt']
ref_taus = ref_drt.get_time_constants()

fig_overview = go.Figure()
for pt in pts:
    drt  = data[pt]['drt']
    t    = drt.get_time_constants()
    g    = drt.get_gammas()
    c    = PT_COLORS.get(pt, '#888')
    ls   = 'solid' if pt in near_pts else 'dash'
    fig_overview.add_trace(go.Scatter(
        x=t, y=g/1000, mode='lines',
        name=f'Pt {pt}{"★" if pt in near_pts else ""}',
        line=dict(color=c, width=1.8, dash=ls),
        hovertemplate=f'Pt {pt}<br>τ=%{{x:.3e}} s<br>γ=%{{y:.3f}} kΩ<extra></extra>'))
    # mark peaks
    pt2, pg2 = drt.get_peaks()
    fig_overview.add_trace(go.Scatter(
        x=pt2, y=pg2/1000, mode='markers', showlegend=False,
        marker=dict(color=c, size=8, symbol='circle',
                    line=dict(color='white', width=1.5)),
        hovertemplate=f'Pt {pt} peak<br>τ=%{{x:.3e}} s<extra></extra>'))

fig_overview.update_layout(**_lo('DRT — All Points  (use peak positions to define windows below)',
                                  h=380,
                                  xkw=dict(type='log', title='τ (s)'),
                                  ykw=dict(title='γ (kΩ)')))
st.plotly_chart(fig_overview, use_container_width=True)

# ── Process window editor ──────────────────────────────────────
st.markdown('#### Process Window Configuration')

col_add, col_reset = st.columns([1,1])
with col_add:
    if st.button('＋ Add Process Window', use_container_width=True):
        st.session_state.processes.append({
            'name': f'Process {len(st.session_state.processes)+1}',
            'tau_lo': 1e-3, 'tau_hi': 1e-1, 'color': '#888888'
        })
        st.rerun()
with col_reset:
    if st.button('↺ Reset to Defaults', use_container_width=True):
        st.session_state.processes = [
            {'name':'HF Process',       'tau_lo':1e-6,  'tau_hi':1e-4,  'color':'#00d4ff'},
            {'name':'Outer Oxide',      'tau_lo':1e-4,  'tau_hi':5e-3,  'color':'#22c55e'},
            {'name':'Inner Cr2O3',      'tau_lo':5e-3,  'tau_hi':5e-2,  'color':'#f59e0b'},
            {'name':'Ion Migration',    'tau_lo':5e-2,  'tau_hi':5e-1,  'color':'#a855f7'},
            {'name':'Slow Dissolution', 'tau_lo':5e-1,  'tau_hi':10.0,  'color':'#ef4444'},
        ]
        st.rerun()

# Edit each process window
procs_updated = []
to_delete = []
for idx, proc in enumerate(st.session_state.processes):
    with st.expander(f"**{proc['name']}**  — τ: {proc['tau_lo']:.1e} → {proc['tau_hi']:.1e} s",
                     expanded=False):
        c1,c2,c3,c4,c5 = st.columns([3,2,2,1,1])
        with c1: new_name  = st.text_input('Process name', value=proc['name'], key=f'n{idx}')
        with c2:
            new_tau_lo = st.number_input(
                'τ min (s)', value=float(proc['tau_lo']),
                format='%.2e', min_value=1e-8, max_value=100.0, key=f'lo{idx}')
        with c3:
            new_tau_hi = st.number_input(
                'τ max (s)', value=float(proc['tau_hi']),
                format='%.2e', min_value=1e-8, max_value=100.0, key=f'hi{idx}')
        with c4:
            # Frequency equivalents
            f_lo = 1/new_tau_hi if new_tau_hi > 0 else 0
            f_hi = 1/new_tau_lo if new_tau_lo > 0 else 0
            st.markdown(f'<div style="font-size:0.72rem;color:#64748b;padding-top:1.6rem;">'
                        f'f: {f_lo:.1f}–{f_hi:.0f} Hz</div>', unsafe_allow_html=True)
        with c5:
            new_color = st.color_picker('Color', value=proc['color'], key=f'c{idx}')
            if st.button('🗑', key=f'd{idx}'):
                to_delete.append(idx)
        procs_updated.append({
            'name': new_name, 'tau_lo': new_tau_lo,
            'tau_hi': new_tau_hi, 'color': new_color
        })

# Apply deletions
for idx in sorted(to_delete, reverse=True):
    procs_updated.pop(idx)
st.session_state.processes = procs_updated
procs = st.session_state.processes

# Show windows on DRT plot
fig_wins = go.Figure()
for pt in pts:
    drt = data[pt]['drt']
    t = drt.get_time_constants(); g = drt.get_gammas()
    c = PT_COLORS.get(pt,'#888'); ls = 'solid' if pt in near_pts else 'dash'
    fig_wins.add_trace(go.Scatter(
        x=t, y=g/1000, mode='lines',
        name=f'Pt {pt}{"★" if pt in near_pts else ""}',
        line=dict(color=c, width=1.8, dash=ls)))

for proc in procs:
    col = proc['color']
    fig_wins.add_vrect(
        x0=proc['tau_lo'], x1=proc['tau_hi'],
        fillcolor=hex_rgba(col, 0.15),
        line=dict(color=col, width=1.5, dash='dot'),
        annotation_text=proc['name'],
        annotation_position='top left',
        annotation_font=dict(color=col, size=10))

fig_wins.update_layout(**_lo('DRT with Process Windows', h=400,
                              xkw=dict(type='log', title='τ (s)'),
                              ykw=dict(title='γ (kΩ)')))
st.plotly_chart(fig_wins, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# SECTION 2 — EXTRACT PEAKS
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="sh">Step 2 — Extracted Peak Parameters</div>', unsafe_allow_html=True)

# Run extraction for all points and all windows
extracted = {}   # {pt: {proc_name: [list of peak dicts]}}
for pt in pts:
    extracted[pt] = {}
    drt = data[pt]['drt']
    for proc in procs:
        peaks = extract_peaks_in_window(drt, proc['tau_lo'], proc['tau_hi'])
        extracted[pt][proc['name']] = peaks

# ── Per-process tabs ───────────────────────────────────────────
proc_names = [p['name'] for p in procs]
tabs = st.tabs([f"**{n}**" for n in proc_names] + ['📋 Full Table'])

for tab_idx, (tab, proc) in enumerate(zip(tabs[:-1], procs)):
    with tab:
        proc_name = proc['name']
        proc_color = proc['color']
        f_lo = 1/proc['tau_hi'] if proc['tau_hi'] > 0 else 0
        f_hi = 1/proc['tau_lo'] if proc['tau_lo'] > 0 else 0

        st.markdown(
            f'<div class="ib" style="border-color:{proc_color};">'
            f'<b>{proc_name}</b> — '
            f'τ window: {proc["tau_lo"]:.2e} → {proc["tau_hi"]:.2e} s &nbsp;|&nbsp; '
            f'f window: {f_lo:.1f} → {f_hi:.0f} Hz</div>',
            unsafe_allow_html=True)

        # Count peaks per point in this window
        peak_counts = {pt: len(extracted[pt][proc_name]) for pt in pts}
        max_peaks   = max(peak_counts.values()) if peak_counts else 0

        if max_peaks == 0:
            st.markdown('<div class="wb">No peaks found in this window for any point. '
                        'Adjust the τ range above.</div>', unsafe_allow_html=True)
            continue

        # Summary metrics
        m_cols = st.columns(len(pts))
        for col, pt in zip(m_cols, pts):
            n = peak_counts[pt]
            zone = '★' if pt in near_pts else ''
            with col:
                st.markdown(
                    f'<div class="card" style="text-align:center;padding:0.8rem;">'
                    f'<div class="lbl">Pt {pt}{zone}</div>'
                    f'<div class="val" style="font-size:1.2rem;color:{proc_color};">{n}</div>'
                    f'<div class="sub">peak{"s" if n!=1 else ""}</div></div>',
                    unsafe_allow_html=True)

        # Build results table
        rows = []
        for pt in pts:
            pks = extracted[pt][proc_name]
            zone = 'Near★' if pt in near_pts else 'Far'
            rs = data[pt]['rs']
            if not pks:
                rows.append({
                    'Pt': pt, 'Zone': zone, 'Rs (kΩ)': round(rs/1000,1),
                    'Peak in window': '—', 'τ_k (s)': '—', 'τ_k (ms)': '—',
                    'f_k (Hz)': '—', 'R_k (kΩ)': '—', 'C_k (µF)': '—',
                    'C_k (F)': '—', 'α': '—',
                })
            else:
                for pk in pks:
                    a = round(pk['alpha_k'],4) if not np.isnan(pk['alpha_k']) else 'N/A'
                    rows.append({
                        'Pt': pt, 'Zone': zone, 'Rs (kΩ)': round(rs/1000,1),
                        'Peak in window': pk['peak_in_window'],
                        'τ_k (s)':  f"{pk['tau_k_s']:.4e}",
                        'τ_k (ms)': round(pk['tau_k_ms'],4),
                        'f_k (Hz)': round(pk['freq_k_hz'],2),
                        'R_k (kΩ)': round(pk['R_k_kOhm'],3),
                        'C_k (µF)': round(pk['C_k_uF'],5),
                        'C_k (F)':  f"{pk['C_k_F']:.4e}",
                        'α':        a,
                    })

        df_tab = pd.DataFrame(rows)
        st.dataframe(df_tab, use_container_width=True, hide_index=True)

        if max_peaks == 0:
            continue

        # ── Plots: R_k and α spatial profiles ─────────────────
        c_left, c_right = st.columns(2)

        with c_left:
            fig_r = go.Figure()
            for pk_num in range(1, max_peaks+1):
                r_vals = []
                x_pts  = []
                for pt in pts:
                    pks = extracted[pt][proc_name]
                    pk  = next((p for p in pks if p['peak_in_window']==pk_num), None)
                    if pk:
                        r_vals.append(pk['R_k_kOhm'])
                        x_pts.append(pt)
                if r_vals:
                    pt_c = [PT_COLORS.get(p,'#888') for p in x_pts]
                    fig_r.add_trace(go.Scatter(
                        x=[f'Pt{p}{"★" if p in near_pts else ""}' for p in x_pts],
                        y=r_vals, mode='lines+markers+text',
                        name=f'Sub-peak {pk_num}',
                        text=[f'{v:.0f}' for v in r_vals],
                        textposition='top center', textfont=dict(size=9),
                        line=dict(color=proc_color, width=2,
                                  dash='solid' if pk_num==1 else 'dash'),
                        marker=dict(color=pt_c, size=10,
                                    line=dict(color='white',width=1.5))))
            fig_r.update_layout(**_lo(f'R_k (kΩ) — {proc_name}', h=360,
                                      xkw=dict(title='Point'),
                                      ykw=dict(title='R_k (kΩ)')))
            st.plotly_chart(fig_r, use_container_width=True)

        with c_right:
            fig_a = go.Figure()
            for pk_num in range(1, max_peaks+1):
                a_vals = []; x_pts = []
                for pt in pts:
                    pks = extracted[pt][proc_name]
                    pk  = next((p for p in pks if p['peak_in_window']==pk_num), None)
                    if pk and not np.isnan(pk['alpha_k']):
                        a_vals.append(pk['alpha_k']); x_pts.append(pt)
                if a_vals:
                    pt_c = [PT_COLORS.get(p,'#888') for p in x_pts]
                    fig_a.add_trace(go.Scatter(
                        x=[f'Pt{p}{"★" if p in near_pts else ""}' for p in x_pts],
                        y=a_vals, mode='lines+markers+text',
                        name=f'Sub-peak {pk_num}',
                        text=[f'{v:.3f}' for v in a_vals],
                        textposition='top center', textfont=dict(size=9),
                        line=dict(color=proc_color, width=2,
                                  dash='solid' if pk_num==1 else 'dash'),
                        marker=dict(color=pt_c, size=10,
                                    line=dict(color='white',width=1.5))))
            fig_a.add_hline(y=1.0, line_color='#22c55e', line_dash='dot',
                            line_width=1.2, annotation_text='α=1 ideal',
                            annotation_font=dict(color='#22c55e',size=9))
            fig_a.update_layout(**_lo(f'α (CPE exponent) — {proc_name}', h=360,
                                      xkw=dict(title='Point'),
                                      ykw=dict(title='α value'),
                                      yaxis_range=[0.7, 1.1]))
            st.plotly_chart(fig_a, use_container_width=True)

        # ── C_k plot ───────────────────────────────────────────
        fig_c = go.Figure()
        for pk_num in range(1, max_peaks+1):
            c_vals = []; x_pts = []
            for pt in pts:
                pks = extracted[pt][proc_name]
                pk  = next((p for p in pks if p['peak_in_window']==pk_num), None)
                if pk:
                    c_vals.append(pk['C_k_uF']); x_pts.append(pt)
            if c_vals:
                pt_c = [PT_COLORS.get(p,'#888') for p in x_pts]
                fig_c.add_trace(go.Scatter(
                    x=[f'Pt{p}{"★" if p in near_pts else ""}' for p in x_pts],
                    y=c_vals, mode='lines+markers+text',
                    name=f'Sub-peak {pk_num}',
                    text=[f'{v:.4f}' for v in c_vals],
                    textposition='top center', textfont=dict(size=9),
                    line=dict(color=proc_color, width=2,
                              dash='solid' if pk_num==1 else 'dash'),
                    marker=dict(color=pt_c, size=10,
                                line=dict(color='white',width=1.5))))
        fig_c.update_layout(**_lo(f'C_k (µF) — {proc_name}', h=320,
                                   xkw=dict(title='Point'),
                                   ykw=dict(title='C_k (µF)')))
        st.plotly_chart(fig_c, use_container_width=True)

# ── Full table tab ─────────────────────────────────────────────
with tabs[-1]:
    st.markdown('<div class="sh">Full Extracted Parameters Table</div>', unsafe_allow_html=True)
    all_rows = []
    for pt in pts:
        zone = 'Near★' if pt in near_pts else 'Far'
        rs   = data[pt]['rs']
        for proc in procs:
            pks = extracted[pt][proc['name']]
            if not pks:
                all_rows.append({
                    'Pt':pt, 'Zone':zone, 'Rs(kΩ)':round(rs/1000,1),
                    'Process':proc['name'], 'τ_win_lo':proc['tau_lo'],
                    'τ_win_hi':proc['tau_hi'], 'Peak#':'—',
                    'τ_k(s)':'—','R_k(kΩ)':'—','C_k(µF)':'—','α':'—'
                })
            else:
                for pk in pks:
                    a = round(pk['alpha_k'],4) if not np.isnan(pk['alpha_k']) else 'N/A'
                    all_rows.append({
                        'Pt':pt, 'Zone':zone, 'Rs(kΩ)':round(rs/1000,1),
                        'Process':proc['name'],
                        'τ_win_lo':proc['tau_lo'], 'τ_win_hi':proc['tau_hi'],
                        'Peak#': pk['peak_in_window'],
                        'τ_k(s)': f"{pk['tau_k_s']:.4e}",
                        'R_k(kΩ)': round(pk['R_k_kOhm'],3),
                        'C_k(µF)': round(pk['C_k_uF'],5),
                        'α': a,
                    })
    df_full = pd.DataFrame(all_rows)
    st.dataframe(df_full, use_container_width=True, hide_index=True)

    # ── Excel download ─────────────────────────────────────────
    thin = Side(style='thin', color='AAAAAA')
    BDR  = Border(left=thin, right=thin, top=thin, bottom=thin)
    CTR  = Alignment(horizontal='center', vertical='center', wrap_text=True)

    def xcl(cell, fill=None, font=None):
        if fill: cell.fill = fill
        if font: cell.font = font
        cell.alignment = CTR; cell.border = BDR

    # Colour map for processes
    proc_fills = {}
    for proc in procs:
        h = proc['color'].lstrip('#')
        r2,g2,b2 = int(h[:2],16),int(h[2:4],16),int(h[4:6],16)
        # lighten for fill
        lr = min(255, r2+160); lg = min(255, g2+160); lb = min(255, b2+160)
        hex_fill = f'{lr:02X}{lg:02X}{lb:02X}'
        proc_fills[proc['name']] = PatternFill('solid', start_color=hex_fill)

    DARK_F = PatternFill('solid', start_color='1C2833')
    HEAD_F = PatternFill('solid', start_color='0E4D7B')
    NEAR_F = PatternFill('solid', start_color='FADBD8')
    FAR_F  = PatternFill('solid', start_color='D6EAF8')
    HF_  = Font(bold=True, color='FFFFFF', name='Arial', size=10)
    NF_  = Font(name='Arial', size=10)
    BF_  = Font(bold=True, name='Arial', size=10)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as ew:
        # Sheet 1: Full table
        df_full.to_excel(ew, sheet_name='All Results', index=False)
        ws_all = ew.sheets['All Results']
        for col in range(1, len(df_full.columns)+1):
            xcl(ws_all.cell(1,col), fill=HEAD_F, font=HF_)
        for row in range(2, len(df_full)+2):
            pt_val  = ws_all.cell(row, 1).value
            proc_nm = ws_all.cell(row, 4).value
            pf      = proc_fills.get(proc_nm, PatternFill('solid', start_color='F0F0F0'))
            nf_r    = NEAR_F if pt_val in near_pts else FAR_F
            for col in range(1, len(df_full.columns)+1):
                f = nf_r if col <= 2 else pf
                xcl(ws_all.cell(row, col), fill=f, font=BF_ if col==2 else NF_)
        for i,col in enumerate(df_full.columns,1):
            ws_all.column_dimensions[
                openpyxl.utils.get_column_letter(i)].width = 15

        # Sheet per process
        for proc in procs:
            proc_rows = [r for r in all_rows if r['Process']==proc['name']]
            if not proc_rows: continue
            df_p = pd.DataFrame(proc_rows)
            sname_s = proc['name'][:28].replace('/','').replace('\\','')
            df_p.to_excel(ew, sheet_name=sname_s, index=False)
            ws_p = ew.sheets[sname_s]
            pf   = proc_fills.get(proc['name'], PatternFill('solid', start_color='F0F0F0'))
            for col in range(1, len(df_p.columns)+1):
                xcl(ws_p.cell(1,col), fill=HEAD_F, font=HF_)
            for row in range(2, len(df_p)+2):
                pt_val = ws_p.cell(row,1).value
                nf_r   = NEAR_F if pt_val in near_pts else FAR_F
                for col in range(1, len(df_p.columns)+1):
                    f = nf_r if col<=2 else pf
                    xcl(ws_p.cell(row,col), fill=f, font=BF_ if col==2 else NF_)
            for i in range(1, len(df_p.columns)+1):
                ws_p.column_dimensions[
                    openpyxl.utils.get_column_letter(i)].width = 15

    buf.seek(0)
    st.download_button(
        '⬇  Download All Results (.xlsx)',
        data=buf,
        file_name=f'{st.session_state.sname.replace(" ","_")}_DRT_peaks.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        use_container_width=True,
    )
