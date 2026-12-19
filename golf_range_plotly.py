import json
import os
from pathlib import Path
import platform
import re
import subprocess
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def parse_left_right_y(val):
    """左右打出角の文字列（左=プラス, 右=マイナス, 欠損・'-'=NaN）を数値変換"""
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    if val_str in ["-", "--", "", "nan", "None"]:
        return np.nan
    try:
        if "右" in val_str:
            return -float(val_str.replace("右", "").strip())
        elif "左" in val_str:
            return float(val_str.replace("左", "").strip())
        else:
            return float(val_str)
    except (ValueError, TypeError):
        return np.nan


def normalize_club_label(club_name):
    """クラブ表記を D, 7i, 9i, PW に正規化"""
    c = str(club_name).lower().strip()
    if c in ["d", "driver", "1w", "dr"]:
        return "D"
    elif c == "7i":
        return "7i"
    elif c == "9i":
        return "9i"
    elif c in ["pw", "pitching wedge"]:
        return "PW"
    return str(club_name).strip()


def load_and_aggregate_trackman_data(data_dir="data"):
    """
    'data/YYYY-MM-DD.csv' 形式のファイルを読み込んで全セッションを統合
    """
    root = Path(data_dir)
    if not (root.is_dir() and list(root.glob("*.csv"))) and (Path("data")).is_dir():
        root = Path("data")

    csv_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})\.csv$")

    matched_files = []
    for csv_file in root.glob("*.csv"):
        match = csv_pattern.match(csv_file.name)
        if match:
            date_str = match.group(1)
            matched_files.append((date_str, csv_file))

    matched_files.sort(key=lambda x: x[0])

    dfs = []
    for date_str, csv_file in matched_files:
        try:
            df = pd.read_csv(csv_file)
            df["date"] = date_str

            if "No." not in df.columns or df["No."].isnull().any():
                df["session_shot_no"] = list(range(1, len(df) + 1))
            else:
                numeric_no = pd.to_numeric(df["No."], errors="coerce")
                fallback_no = pd.Series(range(1, len(df) + 1), index=df.index)
                df["session_shot_no"] = numeric_no.fillna(fallback_no).astype(int)

            dfs.append(df)
        except Exception as e:
            print(f"Failed to read {csv_file}: {e}")

    if not dfs:
        print(f"No CSV files found in '{root}'.")
        return pd.DataFrame()

    full_df = pd.concat(dfs, ignore_index=True)
    full_df["global_shot_no"] = range(1, len(full_df) + 1)

    num_cols = [
        "キャリー (yds)",
        "トータル (yds)",
        "ボールスピード (m/s)",
        "最高到達点 (yds)",
        "打出角 (度)",
    ]
    for col in num_cols:
        if col in full_df.columns:
            full_df[col] = pd.to_numeric(full_df[col], errors="coerce")

    if "トータル (yds)" not in full_df.columns:
        full_df["トータル (yds)"] = np.nan

    if "Club-type" not in full_df.columns:
        full_df["Club-type"] = "9i"
    else:
        full_df["Club-type"] = (
            full_df["Club-type"].fillna("9i").astype(str).str.strip()
        )

    if "左右打出角 (度)" in full_df.columns:
        full_df["左右打出角_y"] = full_df["左右打出角 (度)"].apply(
            parse_left_right_y
        )
    else:
        full_df["左右打出角_y"] = np.nan

    if "打出角 (度)" in full_df.columns:
        full_df["打出角_num"] = full_df["打出角 (度)"].fillna(0.0)
    else:
        full_df["打出角_num"] = 0.0

    if "最高到達点 (yds)" in full_df.columns:
        full_df["最高到達点_num"] = full_df["最高到達点 (yds)"].fillna(0.0)
    else:
        full_df["最高到達点_num"] = 0.0

    return full_df


def build_trackman_figures(
    df,
    height_scale=1.0,
    launch_scale=0.6,
    min_peak_height=3,
    min_launch_angle=5,
):
    """上段（Carry/Total）と下段（左右打出角）を独立した2つの go.Figure として生成"""
    if df.empty:
        print("DataFrame is empty.")
        return None, None, "", []

    def get_club_symbol(club_name):
        label = normalize_club_label(club_name)
        if label == "D":
            return "square"
        elif label == "7i":
            return "triangle-up"
        elif label == "9i":
            return "circle"
        elif label == "PW":
            return "diamond"
        return "circle"

    def fmt_val(val, unit=""):
        if pd.isna(val):
            return "N/A"
        if isinstance(val, (int, float, np.floating, np.integer)):
            return f"{val:.1f}{unit}"
        return f"{val}{unit}"

    hover_top_carry = {
        idx: (
            f"<b>Date:</b> {row['date']}<br>"
            f"<b>Club:</b> {row['Club-type']}<br>"
            f"<b>Shot:</b> #{row['session_shot_no']} (Total #{row['global_shot_no']})<br>"
            f"<b>Carry:</b> {fmt_val(row.get('キャリー (yds)'), ' yds')}<br>"
            f"<b>Total:</b> {fmt_val(row.get('トータル (yds)'), ' yds')}<br>"
            f"<b>Ball Speed:</b> {fmt_val(row.get('ボールスピード (m/s)'), ' m/s')}<br>"
            f"<b>Peak Height:</b> {fmt_val(row.get('最高到達点 (yds)'), ' yds')}"
        )
        for idx, row in df.iterrows()
    }

    hover_top_total = {
        idx: (
            f"<b>Date:</b> {row['date']}<br>"
            f"<b>Club:</b> {row['Club-type']}<br>"
            f"<b>Shot:</b> #{row['session_shot_no']} (Total #{row['global_shot_no']})<br>"
            f"<b>Total:</b> {fmt_val(row.get('トータル (yds)'), ' yds')}<br>"
            f"<b>Carry:</b> {fmt_val(row.get('キャリー (yds)'), ' yds')}<br>"
            f"<b>Ball Speed:</b> {fmt_val(row.get('ボールスピード (m/s)'), ' m/s')}<br>"
            f"<b>Peak Height:</b> {fmt_val(row.get('最高到達点 (yds)'), ' yds')}"
        )
        for idx, row in df.iterrows()
    }

    hover_bottom = {
        idx: (
            f"<b>Date:</b> {row['date']}<br>"
            f"<b>Club:</b> {row['Club-type']}<br>"
            f"<b>Shot:</b> #{row['session_shot_no']} (Total #{row['global_shot_no']})<br>"
            f"<b>Horiz. Launch:</b> {fmt_val(row.get('左右打出角_y'), '°')}<br>"
            f"<b>Ball Speed:</b> {fmt_val(row.get('ボールスピード (m/s)'), ' m/s')}<br>"
            f"<b>Launch Angle:</b> {fmt_val(row.get('打出角 (度)'), '°')}"
        )
        for idx, row in df.iterrows()
    }

    df["peak_height_sizes"] = (
        df["最高到達点_num"].clip(lower=min_peak_height) * height_scale
    )
    df["launch_angle_sizes"] = (
        df["打出角_num"].clip(lower=min_launch_angle) * launch_scale
    )
    df["club_norm"] = df["Club-type"].apply(normalize_club_label)

    fig_top = go.Figure()
    fig_bot = go.Figure()

    unique_clubs = df["Club-type"].unique()
    COLORMAP = "Turbo"

    carry_trace_indices = []
    total_trace_indices = []
    carry_trace_map = {}
    total_trace_map = {}
    horiz_trace_map = {}

    for club in unique_clubs:
        sub = df[df["Club-type"] == club]
        sym = get_club_symbol(club)
        c_norm = normalize_club_label(club)

        # 上段A: Carry
        fig_top.add_trace(
            go.Scatter(
                x=sub["global_shot_no"],
                y=sub["キャリー (yds)"],
                mode="markers",
                visible=True,
                hoverinfo="text",
                hovertext=[hover_top_carry[idx] for idx in sub.index],
                showlegend=False,
                marker=dict(
                    symbol=sym,
                    size=sub["peak_height_sizes"],
                    color=sub["ボールスピード (m/s)"],
                    colorscale=COLORMAP,
                    cmin=0,
                    cmax=50,
                    showscale=False,
                    line=dict(width=0.8, color="#222222"),
                    opacity=0.85,
                ),
                name=f"Carry_{club}",
            )
        )
        c_idx = len(fig_top.data) - 1
        carry_trace_indices.append(c_idx)
        carry_trace_map.setdefault(c_norm, []).append(c_idx)

        # 上段B: Total
        fig_top.add_trace(
            go.Scatter(
                x=sub["global_shot_no"],
                y=sub["トータル (yds)"],
                mode="markers",
                visible=False,
                hoverinfo="text",
                hovertext=[hover_top_total[idx] for idx in sub.index],
                showlegend=False,
                marker=dict(
                    symbol=sym,
                    size=sub["peak_height_sizes"],
                    color=sub["ボールスピード (m/s)"],
                    colorscale=COLORMAP,
                    cmin=0,
                    cmax=50,
                    showscale=False,
                    line=dict(width=0.8, color="#222222"),
                    opacity=0.85,
                ),
                name=f"Total_{club}",
            )
        )
        t_idx = len(fig_top.data) - 1
        total_trace_indices.append(t_idx)
        total_trace_map.setdefault(c_norm, []).append(t_idx)

        # 下段: 左右打出角
        fig_bot.add_trace(
            go.Scatter(
                x=sub["global_shot_no"],
                y=sub["左右打出角_y"],
                mode="markers",
                visible=True,
                hoverinfo="text",
                hovertext=[hover_bottom[idx] for idx in sub.index],
                showlegend=False,
                marker=dict(
                    symbol=sym,
                    size=sub["launch_angle_sizes"],
                    color=sub["ボールスピード (m/s)"],
                    colorscale=COLORMAP,
                    cmin=0,
                    cmax=50,
                    showscale=False,
                    line=dict(width=0.8, color="#222222"),
                    opacity=0.85,
                ),
                name=f"Horiz_{club}",
            )
        )
        h_idx = len(fig_bot.data) - 1
        horiz_trace_map.setdefault(c_norm, []).append(h_idx)

    # --- クラブ別 Max ハイライトトレース (D, 7i, 9i / PW除外) ---
    max_target_clubs = [
        {"club": "D", "color": "#b71c1c", "star_color": "#e53935"},
        {"club": "7i", "color": "#0d47a1", "star_color": "#1e88e5"},
        {"club": "9i", "color": "#e65100", "star_color": "#fb8c00"},
    ]
    max_trace_map = {}

    for m_cfg in max_target_clubs:
        c_key = m_cfg["club"]
        c_sub = df[df["club_norm"] == c_key]
        init_x = 0
        init_y = 0
        init_vis = False
        init_txt = ""

        if (
            not c_sub.empty
            and "キャリー (yds)" in c_sub.columns
            and not c_sub["キャリー (yds)"].dropna().empty
        ):
            m_idx = c_sub["キャリー (yds)"].idxmax()
            init_y = float(c_sub.loc[m_idx, "キャリー (yds)"])
            init_x = int(c_sub.loc[m_idx, "global_shot_no"])
            init_vis = True
            init_txt = f"<b>[{c_key}] All-Time Max: {int(round(init_y))} yds</b>"

        fig_top.add_trace(
            go.Scatter(
                x=[init_x],
                y=[init_y],
                mode="text+markers",
                visible=init_vis,
                text=[init_txt],
                textposition="top center",
                textfont=dict(size=12, color=m_cfg["color"]),
                marker=dict(
                    symbol="star",
                    size=14,
                    color=m_cfg["star_color"],
                    line=dict(width=1.3, color="black"),
                ),
                hoverinfo="skip",
                showlegend=False,
                name=f"MaxHighlight_{c_key}",
            )
        )
        max_trace_map[c_key] = len(fig_top.data) - 1

    shot_dist_list = []
    for _, r in df.iterrows():
        c_val = r.get("キャリー (yds)")
        t_val = r.get("トータル (yds)")
        shot_dist_list.append({
            "x": int(r["global_shot_no"]),
            "club": r["club_norm"],
            "carry": float(c_val) if pd.notna(c_val) else None,
            "total": float(t_val) if pd.notna(t_val) else None,
        })

    # 全期間最大値（Carry / Total それぞれ見切れ防止用に算出）
    carry_series = df["キャリー (yds)"].dropna()
    total_series = df["トータル (yds)"].dropna()
    all_time_max_carry = float(carry_series.max()) if not carry_series.empty else 160.0
    all_time_max_total = (
        float(total_series.max()) if not total_series.empty else all_time_max_carry
    )

    # 中心線 (0度)
    fig_bot.add_hline(
        y=0,
        line_dash="solid",
        line_color="red",
        line_width=1,
        layer="above",
    )

    # --- 各セッション区切り破線・日付・統計 ---
    unique_dates = df["date"].unique()
    session_ranges = []
    session_options = []
    session_meta = []
    daily_stats_dict = {}

    initial_xlim = [0, len(df) + 5]

    for i, date_str in enumerate(unique_dates):
        sub = df[df["date"] == date_str]
        start_x = int(sub["global_shot_no"].min())
        end_x = int(sub["global_shot_no"].max())
        s_range = [start_x - 1, end_x + 1]
        session_ranges.append(s_range)

        text_x = start_x - 0.2
        session_meta.append({"date": date_str, "x": text_x})
        session_options.append({
            "idx": i,
            "date": date_str,
            "label": f"{date_str} ({len(sub)} shots)",
            "range": s_range,
        })

        if i > 0:
            sep_x = start_x - 0.5
            for f_obj in (fig_top, fig_bot):
                f_obj.add_vline(
                    x=sep_x,
                    line_dash="dot",
                    line_color="rgba(100, 100, 100, 0.55)",
                    line_width=1.2,
                )

        club_stats_blocks = []
        for c_name in sub["Club-type"].unique():
            c_sub = sub[sub["Club-type"] == c_name]
            n_c = len(c_sub)

            c_carry = c_sub["キャリー (yds)"].dropna()
            carry_str = "N/A"
            if not c_carry.empty:
                c_max_carry = c_carry.max()
                c_avg_carry = c_carry.mean()
                c_sd_carry = c_carry.std()
                sd_part = f" ± {c_sd_carry:.1f}" if pd.notna(c_sd_carry) else ""
                carry_str = f"avg {c_avg_carry:.1f}{sd_part} yds (max {c_max_carry:.1f})"

            c_total = c_sub["トータル (yds)"].dropna()
            total_str = "N/A"
            if not c_total.empty:
                c_max_total = c_total.max()
                c_avg_total = c_total.mean()
                c_sd_total = c_total.std()
                sd_part = f" ± {c_sd_total:.1f}" if pd.notna(c_sd_total) else ""
                total_str = f"avg {c_avg_total:.1f}{sd_part} yds (max {c_max_total:.1f})"

            c_speed = c_sub["ボールスピード (m/s)"].dropna()
            speed_str = "N/A"
            if not c_speed.empty:
                c_max_speed = c_speed.max()
                c_avg_speed = c_speed.mean()
                c_sd_speed = c_speed.std()
                sd_part = f" ± {c_sd_speed:.1f}" if pd.notna(c_sd_speed) else ""
                speed_str = f"avg {c_avg_speed:.1f}{sd_part} m/s (max {c_max_speed:.1f})"

            c_launch = c_sub["打出角 (度)"].dropna()
            launch_str = f"{c_launch.mean():.1f}°" if not c_launch.empty else "N/A"

            c_horiz = c_sub["左右打出角_y"].dropna()
            if not c_horiz.empty:
                h_mean = c_horiz.mean()
                if h_mean > 0.3:
                    horiz_str = f"L {abs(h_mean):.1f}°"
                elif h_mean < -0.3:
                    horiz_str = f"R {abs(h_mean):.1f}°"
                else:
                    horiz_str = f"Straight ({h_mean:+.1f}°)"
            else:
                horiz_str = "N/A"

            block = (
                f"<div style='margin-bottom:6px;'>"
                f"<b>【 {c_name} 】</b> ({n_c} shots)<br>"
                f"  • <b>Carry:</b> {carry_str}<br>"
                f"  • <b>Total:</b> {total_str}<br>"
                f"  • <b>Speed:</b> {speed_str}<br>"
                f"  • <b>Launch:</b> avg {launch_str} | <b>Horiz:</b> {horiz_str}"
                f"</div>"
            )
            club_stats_blocks.append(block)

        stats_html = (
            f"<div style='font-family:sans-serif; font-size:13px; line-height:1.4; color:#222;'>"
            f"<div style='font-size:14px; font-weight:bold; border-bottom:1px solid #ccc; padding-bottom:4px; margin-bottom:6px;'>"
            f"📅 Session: {date_str} (Total {len(sub)} shots)</div>"
            + "".join(club_stats_blocks)
            + "</div>"
        )
        daily_stats_dict[date_str] = stats_html

        for f_obj in (fig_top, fig_bot):
            f_obj.add_annotation(
                x=text_x,
                y=0.96,
                xref="x",
                yref="y domain",
                text=f"<b>{date_str}</b>",
                showarrow=False,
                textangle=-90,
                font=dict(size=14, color="rgba(150, 150, 150, 0.45)"),
                xanchor="left",
                yanchor="top",
            )

    # L / R テキスト
    fig_bot.add_annotation(
        x=0.01,
        y=0.94,
        xref="x domain",
        yref="y domain",
        text="<b>L</b>",
        showarrow=False,
        font=dict(size=18, color="navy"),
        align="left",
    )
    fig_bot.add_annotation(
        x=0.01,
        y=0.06,
        xref="x domain",
        yref="y domain",
        text="<b>R</b>",
        showarrow=False,
        font=dict(size=18, color="navy"),
        align="left",
    )

    # 初期ylimは全期間 Carry 最大値以上に余裕を持たせる（20yds切り上げ）
    padded_init = max(all_time_max_carry * 1.12, all_time_max_carry + 15)
    initial_ymax = int(np.ceil(padded_init / 20.0) * 20)

    fig_top.update_layout(
        title=dict(
            text="Carry & Peak Height",
            font=dict(size=13, color="#1e293b"),
            x=0.5,
            xanchor="center",
            y=0.97,
        ),
        xaxis=dict(
            range=initial_xlim,
            showticklabels=False,
            zeroline=False,
            automargin=False,
        ),
        yaxis=dict(
            title=dict(text="Carry (yds)", font=dict(size=12)),
            range=[0, initial_ymax],
            fixedrange=True,
            automargin=False,
        ),
        height=320,
        dragmode="pan",
        template="plotly_white",
        showlegend=False,
        margin=dict(t=26, b=4, l=52, r=14),
    )

    fig_bot.update_layout(
        title=dict(
            text="Horiz. Launch Angle & Launch Angle",
            font=dict(size=13, color="#1e293b"),
            x=0.5,
            xanchor="center",
            y=0.97,
        ),
        xaxis=dict(
            title=dict(text="Shot #", font=dict(size=12)),
            range=initial_xlim,
            zeroline=False,
            automargin=False,
        ),
        yaxis=dict(
            title=dict(text="Horiz. Angle (°)", font=dict(size=12)),
            range=[-35, 35],
            fixedrange=True,
            automargin=False,
        ),
        height=310,
        dragmode="pan",
        template="plotly_white",
        showlegend=False,
        margin=dict(t=24, b=36, l=52, r=14),
    )

    post_script = f"""
    (function() {{
        var sessionRanges = {json.dumps(session_ranges)};
        var sessionMeta = {json.dumps(session_meta)};
        var dailyStats = {json.dumps(daily_stats_dict)};
        var shotDistList = {json.dumps(shot_dist_list)};
        var totalShots = {len(df) + 5};
        var maxTraceMap = {json.dumps(max_trace_map)};
        var carryTraceIndices = {json.dumps(carry_trace_indices)};
        var totalTraceIndices = {json.dumps(total_trace_indices)};
        var carryTraceMap = {json.dumps(carry_trace_map)};
        var totalTraceMap = {json.dumps(total_trace_map)};
        var horizTraceMap = {json.dumps(horiz_trace_map)};
        var allTimeMaxCarry = {all_time_max_carry};
        var allTimeMaxTotal = {all_time_max_total};
        var initialXlim = {json.dumps(initial_xlim)};

        var currentDistMode = 'carry';
        var hiddenClubs = {{}};
        var isSyncing = false;

        function getTopGd() {{
            var el = document.getElementById('plot-top');
            return el ? el.querySelector('.plotly-graph-div') : null;
        }}
        function getBotGd() {{
            var el = document.getElementById('plot-bot');
            return el ? el.querySelector('.plotly-graph-div') : null;
        }}

        function checkIsMobile() {{
            return Math.min(window.innerWidth, window.innerHeight) < 600;
        }}

        function calcYMax(modeKey, visibleMaxVal) {{
            var baseAll = (modeKey === 'total') ? allTimeMaxTotal : allTimeMaxCarry;
            var candidate = Math.max(baseAll || 0, visibleMaxVal || 0);
            if (!isFinite(candidate) || candidate <= 0) {{
                return 160;
            }}
            // 全期間最大値以上に余裕を持たせ、20yds単位で切り上げ
            var padded = Math.max(candidate * 1.12, candidate + 15);
            return Math.ceil(padded / 20) * 20;
        }}

        // 2つの独立したグラフをコンテナ幅にフィットさせる（ドメイン崩壊ゼロ）
        function fitPlotsToWidth() {{
            var topGd = getTopGd();
            var botGd = getBotGd();
            var wrapper = document.getElementById('chart-wrapper');
            if (!topGd || !botGd || !wrapper) return;

            var w = Math.floor(wrapper.getBoundingClientRect().width);
            if (!w || w < 100) w = window.innerWidth;

            var isMobile = checkIsMobile();
            var isLandscape = isMobile && (window.innerWidth > window.innerHeight);

            var topH = isMobile ? (isLandscape ? 185 : 340) : 330;
            var botH = isMobile ? (isLandscape ? 180 : 330) : 320;
            var leftM = isMobile ? 44 : 58;

            Plotly.relayout(topGd, {{
                width: w,
                height: topH,
                margin: {{ t: 24, b: 4, l: leftM, r: 14 }}
            }});
            Plotly.relayout(botGd, {{
                width: w,
                height: botH,
                margin: {{ t: 22, b: 34, l: leftM, r: 14 }}
            }});
        }}

        function syncSessionUI(targetRange) {{
            var topGd = getTopGd();
            if (!topGd || !topGd._fullLayout || !topGd._fullLayout.xaxis) return;
            var curX0 = targetRange ? targetRange[0] : topGd._fullLayout.xaxis.range[0];
            var curX1 = targetRange ? targetRange[1] : topGd._fullLayout.xaxis.range[1];
            var curSpan = curX1 - curX0;
            var curCenter = (curX0 + curX1) / 2;

            var selectVal = "all";
            var activeDateKey = null;

            if (curSpan < totalShots * 0.7 && sessionRanges.length > 0) {{
                var closestIdx = 0;
                var minDiff = Infinity;
                for (var i = 0; i < sessionRanges.length; i++) {{
                    var sCenter = (sessionRanges[i][0] + sessionRanges[i][1]) / 2;
                    var diff = Math.abs(curCenter - sCenter);
                    if (diff < minDiff) {{
                        minDiff = diff;
                        closestIdx = i;
                    }}
                }}
                selectVal = String(closestIdx);
                if (sessionMeta[closestIdx]) {{
                    activeDateKey = sessionMeta[closestIdx].date;
                }}
            }}

            document.querySelectorAll('.tm-session-select').forEach(function(sel) {{
                sel.value = selectVal;
            }});

            var mobileStatsEl = document.getElementById('tm-mobile-stats');
            if (mobileStatsEl) {{
                if (activeDateKey && dailyStats[activeDateKey]) {{
                    mobileStatsEl.innerHTML = dailyStats[activeDateKey];
                }} else {{
                    var latestDate = sessionMeta.length > 0 ? sessionMeta[sessionMeta.length - 1].date : null;
                    var hint = "<div style='font-size:11px; color:#546e7a; margin-bottom:6px;'>💡 <b>&lt; &gt;</b> や日付プルダウンで各セッション詳細を表示</div>";
                    mobileStatsEl.innerHTML = hint + (latestDate && dailyStats[latestDate] ? dailyStats[latestDate] : "");
                }}
            }}
        }}

        function updateVisibleMaxDist(targetRange) {{
            var topGd = getTopGd();
            if (!topGd || !topGd._fullLayout || !topGd._fullLayout.xaxis) return;
            var curX0 = targetRange ? targetRange[0] : topGd._fullLayout.xaxis.range[0];
            var curX1 = targetRange ? targetRange[1] : topGd._fullLayout.xaxis.range[1];
            var curSpan = curX1 - curX0;
            var isDefault = (curSpan >= totalShots * 0.7);
            var modeKey = currentDistMode;

            var targetClubs = ['D', '7i', '9i'];
            var bestByClub = {{
                'D': {{ val: -Infinity, shot: null }},
                '7i': {{ val: -Infinity, shot: null }},
                '9i': {{ val: -Infinity, shot: null }}
            }};
            var visibleMaxVal = 0;

            for (var i = 0; i < shotDistList.length; i++) {{
                var s = shotDistList[i];
                if (s.x >= curX0 && s.x <= curX1) {{
                    if (hiddenClubs[s.club]) continue;
                    var val = s[modeKey];
                    if (val !== null && val !== undefined && !isNaN(val)) {{
                        if (val > visibleMaxVal) visibleMaxVal = val;
                        if (bestByClub.hasOwnProperty(s.club) && val > bestByClub[s.club].val) {{
                            bestByClub[s.club].val = val;
                            bestByClub[s.club].shot = s;
                        }}
                    }}
                }}
            }}

            var targetYMax = calcYMax(modeKey, visibleMaxVal);
            var currentYRange = topGd._fullLayout.yaxis ? topGd._fullLayout.yaxis.range : null;
            if (!currentYRange || Math.abs(currentYRange[1] - targetYMax) > 0.5) {{
                Plotly.relayout(topGd, {{ 'yaxis.range': [0, targetYMax] }});
            }}

            targetClubs.forEach(function(clubKey) {{
                var traceIdx = maxTraceMap[clubKey];
                if (traceIdx === undefined) return;
                if (hiddenClubs[clubKey]) {{
                    Plotly.restyle(topGd, {{ 'visible': false }}, [traceIdx]);
                    return;
                }}
                var best = bestByClub[clubKey];
                if (best.shot && best.val > -Infinity) {{
                    var labelText = isDefault ?
                        ("<b>[" + clubKey + "] All-Time Max: " + Math.round(best.val) + " yds</b>") :
                        ("<b>[" + clubKey + "] Max: " + Math.round(best.val) + " yds</b>");

                    Plotly.restyle(topGd, {{
                        'x': [[best.shot.x]],
                        'y': [[best.val]],
                        'text': [[labelText]],
                        'visible': true
                    }}, [traceIdx]);
                }} else {{
                    Plotly.restyle(topGd, {{ 'visible': false }}, [traceIdx]);
                }}
            }});
        }}

        function setBothXRange(target) {{
            var topGd = getTopGd();
            var botGd = getBotGd();
            if (!topGd || !botGd) return;
            isSyncing = true;
            Promise.all([
                Plotly.relayout(topGd, {{ 'xaxis.range': target }}),
                Plotly.relayout(botGd, {{ 'xaxis.range': target }})
            ]).then(function() {{
                isSyncing = false;
                syncSessionUI(target);
                updateVisibleMaxDist(target);
            }});
        }}

        window.tmNav = function(action) {{
            var topGd = getTopGd();
            if (!topGd || !topGd._fullLayout || !topGd._fullLayout.xaxis) return;

            var curX = topGd._fullLayout.xaxis.range;
            var curCenter = (curX[0] + curX[1]) / 2;
            var curSpan = curX[1] - curX[0];
            var isDefault = (curSpan >= totalShots * 0.7);

            var closestIdx = 0;
            var minDiff = Infinity;
            for (var i = 0; i < sessionRanges.length; i++) {{
                var sCenter = (sessionRanges[i][0] + sessionRanges[i][1]) / 2;
                var diff = Math.abs(curCenter - sCenter);
                if (diff < minDiff) {{
                    minDiff = diff;
                    closestIdx = i;
                }}
            }}

            var target = null;
            if (action === 'first') {{
                target = sessionRanges[0];
            }} else if (action === 'last') {{
                target = sessionRanges[sessionRanges.length - 1];
            }} else if (action === 'next') {{
                target = isDefault ? sessionRanges[0] : sessionRanges[Math.min(sessionRanges.length - 1, closestIdx + 1)];
            }} else if (action === 'prev') {{
                target = isDefault ? sessionRanges[sessionRanges.length - 1] : sessionRanges[Math.max(0, closestIdx - 1)];
            }} else if (action === 'zoom_in') {{
                var newSpan = Math.max(4, curSpan / 2);
                target = [curCenter - newSpan / 2, curCenter + newSpan / 2];
            }} else if (action === 'zoom_out') {{
                var newSpan = curSpan * 2;
                target = (newSpan >= totalShots) ? initialXlim : [Math.max(0, curCenter - newSpan / 2), Math.min(totalShots, curCenter + newSpan / 2)];
            }} else if (action === 'reset') {{
                target = initialXlim;
            }}

            if (target) setBothXRange(target);
        }};

        window.tmToggleClub = function(clubKey) {{
            hiddenClubs[clubKey] = !hiddenClubs[clubKey];
            var isHidden = !!hiddenClubs[clubKey];

            document.querySelectorAll('.tm-club-toggle').forEach(function(btn) {{
                if (btn.dataset.club === clubKey) {{
                    btn.classList.toggle('active', !isHidden);
                    btn.setAttribute('aria-pressed', String(!isHidden));
                }}
            }});

            var topGd = getTopGd();
            var botGd = getBotGd();
            var showCarry = (currentDistMode === 'carry');

            if (topGd) {{
                var cIndices = carryTraceMap[clubKey] || [];
                var tIndices = totalTraceMap[clubKey] || [];
                if (cIndices.length) {{
                    Plotly.restyle(topGd, {{ 'visible': isHidden ? false : showCarry }}, cIndices);
                }}
                if (tIndices.length) {{
                    Plotly.restyle(topGd, {{ 'visible': isHidden ? false : !showCarry }}, tIndices);
                }}
                var mIdx = maxTraceMap[clubKey];
                if (mIdx !== undefined && isHidden) {{
                    Plotly.restyle(topGd, {{ 'visible': false }}, [mIdx]);
                }}
            }}
            if (botGd) {{
                var hIndices = horizTraceMap[clubKey] || [];
                if (hIndices.length) {{
                    Plotly.restyle(botGd, {{ 'visible': !isHidden }}, hIndices);
                }}
            }}
            updateVisibleMaxDist();
        }};

        window.tmSwitchMode = function(mode) {{
            if (mode === currentDistMode) return;
            currentDistMode = mode;

            document.querySelectorAll('.tm-mode-btn').forEach(function(btn) {{
                if (btn.dataset.mode === mode) btn.classList.add('active');
                else btn.classList.remove('active');
            }});

            var topGd = getTopGd();
            if (!topGd) return;

            var showCarry = (mode === 'carry');
            var yTitle = showCarry ? "Carry (yds)" : "Total (yds)";
            var subTitle = showCarry ? "Carry & Peak Height" : "Total & Peak Height";

            var promises = [];
            Object.keys(carryTraceMap).forEach(function(cKey) {{
                var isHidden = !!hiddenClubs[cKey];
                var cIdxList = carryTraceMap[cKey] || [];
                var tIdxList = totalTraceMap[cKey] || [];
                if (cIdxList.length) {{
                    promises.push(Plotly.restyle(topGd, {{ 'visible': isHidden ? false : showCarry }}, cIdxList));
                }}
                if (tIdxList.length) {{
                    promises.push(Plotly.restyle(topGd, {{ 'visible': isHidden ? false : !showCarry }}, tIdxList));
                }}
            }});

            Promise.all(promises)
            .then(function() {{
                return Plotly.relayout(topGd, {{
                    'yaxis.title.text': yTitle,
                    'title.text': subTitle
                }});
            }})
            .then(function() {{
                updateVisibleMaxDist();
            }});
        }};

        window.tmSetDragMode = function(dmode) {{
            document.querySelectorAll('.tm-drag-btn').forEach(function(btn) {{
                if (btn.dataset.drag === dmode) btn.classList.add('active');
                else btn.classList.remove('active');
            }});
            var topGd = getTopGd();
            var botGd = getBotGd();
            if (topGd) Plotly.relayout(topGd, {{ 'dragmode': dmode }});
            if (botGd) Plotly.relayout(botGd, {{ 'dragmode': dmode }});
        }};

        window.tmSelectSession = function(val) {{
            var target = (val === 'all') ? initialXlim : sessionRanges[parseInt(val, 10)];
            if (target) setBothXRange(target);
        }};

        // PC用ホバーツールチップ（3秒遅延）
        var tooltip = document.createElement('div');
        tooltip.id = 'tm-date-tooltip';
        tooltip.style.position = 'fixed';
        tooltip.style.display = 'none';
        tooltip.style.zIndex = '99999';
        tooltip.style.backgroundColor = 'rgba(255, 255, 255, 0.96)';
        tooltip.style.border = '1px solid #78909c';
        tooltip.style.borderRadius = '6px';
        tooltip.style.padding = '10px 14px';
        tooltip.style.boxShadow = '0 4px 14px rgba(0,0,0,0.18)';
        tooltip.style.pointerEvents = 'none';
        tooltip.style.maxWidth = '360px';
        document.body.appendChild(tooltip);

        var hoverTimer = null;
        var pendingDate = null;
        var activeDate = null;
        var lastMouseX = 0;
        var lastMouseY = 0;

        function positionTooltip(clientX, clientY) {{
            var posX = clientX + 15;
            var posY = clientY + 15;
            if (posX + 360 > window.innerWidth) posX = clientX - 375;
            if (posY + 260 > window.innerHeight) posY = clientY - 270;
            tooltip.style.left = posX + 'px';
            tooltip.style.top = posY + 'px';
        }}

        function hideSessionTooltip() {{
            if (hoverTimer) {{
                clearTimeout(hoverTimer);
                hoverTimer = null;
            }}
            pendingDate = null;
            activeDate = null;
            tooltip.style.display = 'none';
        }}

        document.addEventListener('mousemove', function(e) {{
            if (checkIsMobile()) return;
            lastMouseX = e.clientX;
            lastMouseY = e.clientY;

            var topGd = getTopGd();
            var botGd = getBotGd();
            if (!topGd || !topGd._fullLayout || !topGd._fullLayout.xaxis) return;

            var targetGd = null;
            [topGd, botGd].forEach(function(g) {{
                if (!g) return;
                var r = g.getBoundingClientRect();
                if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {{
                    targetGd = g;
                }}
            }});

            if (!targetGd) {{
                hideSessionTooltip();
                return;
            }}

            var rect = targetGd.getBoundingClientRect();
            var fl = targetGd._fullLayout;
            var mousePixelX = e.clientX - rect.left - fl.xaxis._offset;
            if (mousePixelX < 0 || mousePixelX > fl.xaxis._length) {{
                hideSessionTooltip();
                return;
            }}

            var xRange = fl.xaxis.range;
            var dataX = xRange[0] + (mousePixelX / fl.xaxis._length) * (xRange[1] - xRange[0]);
            var thresholdDataX = Math.max(0.5, (20 / fl.xaxis._length) * (xRange[1] - xRange[0]));

            var matchedDate = null;
            for (var i = 0; i < sessionMeta.length; i++) {{
                if (Math.abs(dataX - sessionMeta[i].x) <= thresholdDataX) {{
                    matchedDate = sessionMeta[i].date;
                    break;
                }}
            }}

            if (matchedDate && dailyStats[matchedDate]) {{
                if (activeDate === matchedDate && tooltip.style.display === 'block') {{
                    positionTooltip(e.clientX, e.clientY);
                    return;
                }}
                if (pendingDate === matchedDate && hoverTimer !== null) return;
                hideSessionTooltip();
                pendingDate = matchedDate;
                hoverTimer = setTimeout(function() {{
                    if (pendingDate === matchedDate && dailyStats[matchedDate]) {{
                        activeDate = matchedDate;
                        tooltip.innerHTML = dailyStats[matchedDate];
                        tooltip.style.display = 'block';
                        positionTooltip(lastMouseX, lastMouseY);
                    }}
                    hoverTimer = null;
                }}, 3000);
            }} else {{
                hideSessionTooltip();
            }}
        }});

        function attachSyncListeners(topGd, botGd) {{
            topGd.on('plotly_relayout', function(ed) {{
                if (isSyncing) return;
                if (ed['xaxis.range[0]'] !== undefined || ed['xaxis.range'] !== undefined) {{
                    var r = topGd._fullLayout.xaxis.range.slice();
                    isSyncing = true;
                    Plotly.relayout(botGd, {{ 'xaxis.range': r }}).then(function() {{
                        isSyncing = false;
                        syncSessionUI(r);
                        updateVisibleMaxDist(r);
                    }});
                }}
            }});
            botGd.on('plotly_relayout', function(ed) {{
                if (isSyncing) return;
                if (ed['xaxis.range[0]'] !== undefined || ed['xaxis.range'] !== undefined) {{
                    var r = botGd._fullLayout.xaxis.range.slice();
                    isSyncing = true;
                    Plotly.relayout(topGd, {{ 'xaxis.range': r }}).then(function() {{
                        isSyncing = false;
                        syncSessionUI(r);
                        updateVisibleMaxDist(r);
                    }});
                }}
            }});
        }}

        function initWhenReady() {{
            var attempts = 0;
            var timer = setInterval(function() {{
                attempts++;
                var topGd = getTopGd();
                var botGd = getBotGd();
                if (topGd && topGd._fullLayout && botGd && botGd._fullLayout) {{
                    clearInterval(timer);
                    fitPlotsToWidth();
                    setTimeout(fitPlotsToWidth, 400);
                    syncSessionUI();
                    updateVisibleMaxDist();
                    attachSyncListeners(topGd, botGd);
                }} else if (attempts > 100) {{
                    clearInterval(timer);
                }}
            }}, 50);
        }}

        if (document.readyState === 'complete') {{
            initWhenReady();
        }} else {{
            window.addEventListener('load', initWhenReady);
        }}

        var resizeTimer = null;
        window.addEventListener('resize', function() {{
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(fitPlotsToWidth, 120);
        }});
        window.addEventListener('orientationchange', function() {{
            setTimeout(fitPlotsToWidth, 150);
        }});
    }})();
    """

    return fig_top, fig_bot, post_script, session_options


def build_toolbar_html(session_options):
    opts_html = ['<option value="all">All Dates</option>']
    for opt in session_options:
        opts_html.append(f'<option value="{opt["idx"]}">{opt["label"]}</option>')
    options_str = "\n".join(opts_html)

    return f"""
    <div class="tm-toolbar">
      <div class="tm-row tm-row-1">
        <div class="tm-btn-group tm-nav-group">
          <button type="button" class="tm-btn" onclick="tmNav('first')" title="First Session">&lt;&lt;</button>
          <button type="button" class="tm-btn" onclick="tmNav('prev')" title="Previous Session">&lt;</button>
          <button type="button" class="tm-btn" onclick="tmNav('next')" title="Next Session">&gt;</button>
          <button type="button" class="tm-btn" onclick="tmNav('last')" title="Latest Session">&gt;&gt;</button>
        </div>
        <div class="tm-btn-group tm-mode-group">
          <button type="button" class="tm-btn tm-mode-btn active" data-mode="carry" onclick="tmSwitchMode('carry')">Carry</button>
          <button type="button" class="tm-btn tm-mode-btn" data-mode="total" onclick="tmSwitchMode('total')">Total</button>
        </div>
      </div>

      <div class="tm-row tm-row-2">
        <div class="tm-btn-group tm-zoom-group">
          <button type="button" class="tm-btn" onclick="tmNav('zoom_in')" title="Zoom In">+</button>
          <button type="button" class="tm-btn" onclick="tmNav('zoom_out')" title="Zoom Out">-</button>
          <button type="button" class="tm-btn" onclick="tmNav('reset')" title="Reset View">Reset</button>
        </div>
        <div class="tm-btn-group tm-desktop-only">
          <button type="button" class="tm-btn tm-drag-btn active" data-drag="pan" onclick="tmSetDragMode('pan')">Pan</button>
          <button type="button" class="tm-btn tm-drag-btn" data-drag="zoom" onclick="tmSetDragMode('zoom')">Zoom</button>
        </div>
        <select class="tm-session-select" onchange="tmSelectSession(this.value)">
          {options_str}
        </select>
      </div>
    </div>
    """


def export_responsive_html(fig_top, fig_bot, post_js, session_options, output_path="index.html"):
    """2つの独立した Plotly 図と純HTML/CSS凡例トグル・カラーバーを備えたページを出力"""
    top_div = fig_top.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"responsive": False, "displayModeBar": False},
    )
    bot_div = fig_bot.to_html(
        full_html=False,
        include_plotlyjs=False,
        post_script=post_js,
        config={"responsive": False, "displayModeBar": False},
    )

    top_toolbar = build_toolbar_html(session_options)

    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0" />
  <title>TrackMan All Session Analysis</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background-color: #ffffff;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Hiragino Sans", sans-serif;
      overflow-x: hidden;
    }}
    #chart-wrapper {{
      width: 100%;
      max-width: 1440px;
      margin: 0 auto;
    }}
    .tm-header-title {{
      margin: 10px 16px 4px 16px;
      font-size: 18px;
      font-weight: 700;
      color: #1e293b;
      text-align: center;
    }}
    .tm-toolbar {{
      position: sticky;
      top: 0;
      z-index: 999;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      background: #f8fafc;
      border-bottom: 1px solid #cbd5e1;
    }}
    .tm-row {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .tm-btn-group {{
      display: inline-flex;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      overflow: hidden;
      background: #ffffff;
    }}
    .tm-btn {{
      appearance: none;
      border: none;
      border-right: 1px solid #cbd5e1;
      background: #ffffff;
      color: #1e293b;
      font-size: 13px;
      font-weight: 600;
      padding: 6px 10px;
      margin: 0;
      cursor: pointer;
      line-height: 1.2;
      touch-action: manipulation;
    }}
    .tm-btn:last-child {{ border-right: none; }}
    .tm-btn:active {{ background: #e2e8f0; }}
    .tm-btn.active {{ background: #1e293b; color: #ffffff; }}
    .tm-session-select {{
      height: 31px;
      padding: 2px 8px;
      font-size: 13px;
      font-weight: 600;
      color: #1e293b;
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }}

    /* 純HTML/CSS 凡例トグル & Turboカラーバー（Plotly SVGに干渉しない） */
    .tm-legend-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 14px;
      margin: 4px 10px 8px 10px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      font-size: 12px;
      color: #1e293b;
    }}
    .tm-club-legend {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-weight: 600;
    }}
    .tm-club-toggle {{
      appearance: none;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 9px;
      border: 1px solid #cbd5e1;
      border-radius: 999px;
      background: #ffffff;
      color: #1e293b;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      touch-action: manipulation;
      transition: opacity 0.15s ease, background-color 0.15s ease;
    }}
    .tm-club-toggle:not(.active) {{
      opacity: 0.42;
      background: #e2e8f0;
      text-decoration: line-through;
    }}
    .tm-sym-sq {{
      display: inline-block; width: 10px; height: 10px; border: 1.5px solid navy;
    }}
    .tm-sym-tri {{
      display: inline-block; width: 0; height: 0;
      border-left: 6px solid transparent; border-right: 6px solid transparent;
      border-bottom: 10px solid navy;
    }}
    .tm-sym-cir {{
      display: inline-block; width: 10px; height: 10px; border: 1.5px solid navy; border-radius: 50%;
    }}
    .tm-sym-dia {{
      display: inline-block; width: 9px; height: 9px; border: 1.5px solid navy; transform: rotate(45deg);
    }}
    .tm-cbar-wrap {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex: 1;
      min-width: 210px;
      max-width: 360px;
    }}
    .tm-cbar-title {{
      font-weight: 600;
      white-space: nowrap;
      font-size: 11px;
    }}
    .tm-cbar-scale {{
      flex: 1;
      display: flex;
      flex-direction: column;
    }}
    .tm-cbar-grad {{
      height: 10px;
      border-radius: 3px;
      border: 1px solid #94a3b8;
      background: linear-gradient(to right,
        #30123b 0%, #4145ab 12%, #2a788e 25%, #22a884 38%,
        #7ad151 50%, #fde725 65%, #fb9b06 78%, #d93806 90%, #7a0403 100%);
    }}
    .tm-cbar-ticks {{
      display: flex;
      justify-content: space-between;
      font-size: 10px;
      color: #475569;
      margin-top: 2px;
    }}

    #tm-mobile-stats {{
      display: none;
      margin: 8px 10px 18px 10px;
      padding: 12px 14px;
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
    }}

    /* スマホ共通（縦・横ともにタイトル非表示・Pan/Zoom非表示・下部統計表示） */
    @media (max-width: 599px), (max-height: 599px) {{
      .tm-header-title {{ display: none !important; }}
      .tm-desktop-only {{ display: none !important; }}
      .tm-legend-bar {{
        margin: 4px 6px 8px 6px;
        padding: 6px 10px;
      }}
      #tm-mobile-stats {{ display: block; }}
    }}

    /* 1. スマホ縦持ち（幅 < 600px）：指先で押しやすい大型2段均等レイアウト */
    @media (max-width: 599px) {{
      .tm-toolbar {{
        flex-direction: column;
        align-items: stretch;
        gap: 5px;
        padding: 5px 6px;
      }}
      .tm-row {{
        display: flex;
        width: 100%;
        gap: 5px;
      }}
      .tm-nav-group {{ flex: 3; display: flex; }}
      .tm-mode-group {{ flex: 2; display: flex; }}
      .tm-zoom-group {{ flex: 3; display: flex; }}
      .tm-session-select {{
        flex: 3;
        height: 38px;
        font-size: 13px;
        padding: 0 6px;
        min-width: 0;
      }}
      .tm-btn {{
        flex: 1;
        height: 38px;
        font-size: 14px;
        padding: 0 4px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
      }}
    }}

    /* 2. スマホ横持ち（幅 >= 600px かつ 高さ < 600px）：1行に集約して縦幅を最大化 */
    @media (min-width: 600px) and (max-height: 599px) {{
      .tm-toolbar {{
        flex-direction: row;
        flex-wrap: nowrap;
        align-items: center;
        gap: 4px;
        padding: 4px 6px;
      }}
      .tm-row {{
        display: flex;
        align-items: center;
        gap: 4px;
      }}
      .tm-row-1 {{ flex: 5; }}
      .tm-row-2 {{ flex: 6; }}
      .tm-nav-group {{ flex: 3; display: flex; }}
      .tm-mode-group {{ flex: 2; display: flex; }}
      .tm-zoom-group {{ flex: 3; display: flex; }}
      .tm-session-select {{
        flex: 3;
        height: 32px;
        font-size: 12px;
        padding: 0 6px;
        min-width: 0;
      }}
      .tm-btn {{
        flex: 1;
        height: 32px;
        font-size: 12px;
        padding: 0 4px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
      }}
    }}

    #plot-top > div,
    #plot-top .plotly-graph-div {{
      height: 330px !important;
    }}
    #plot-bot {{
      margin-top: -8px;
    }}
    #plot-bot > div,
    #plot-bot .plotly-graph-div {{
      height: 320px !important;
    }}
    @media (max-width: 599px) {{
      #plot-top > div,
      #plot-top .plotly-graph-div {{
        height: 340px !important;
      }}
      #plot-bot > div,
      #plot-bot .plotly-graph-div {{
        height: 330px !important;
      }}
    }}
    @media (min-width: 600px) and (max-height: 599px) {{
      #plot-top > div,
      #plot-top .plotly-graph-div {{
        height: 185px !important;
      }}
      #plot-bot > div,
      #plot-bot .plotly-graph-div {{
        height: 180px !important;
      }}
    }}
  </style>
</head>
<body>
  <div id="chart-wrapper">
    <div class="tm-header-title">TrackMan All Session Analysis</div>
    {top_toolbar}
    <div id="plot-top">{top_div}</div>
    <div id="plot-bot">{bot_div}</div>
    <div class="tm-legend-bar">
      <div class="tm-club-legend" role="group" aria-label="Club visibility toggles">
        <button type="button" class="tm-club-toggle active" data-club="D" aria-pressed="true" onclick="tmToggleClub('D')"><span class="tm-sym-sq"></span>D</button>
        <button type="button" class="tm-club-toggle active" data-club="7i" aria-pressed="true" onclick="tmToggleClub('7i')"><span class="tm-sym-tri"></span>7i</button>
        <button type="button" class="tm-club-toggle active" data-club="9i" aria-pressed="true" onclick="tmToggleClub('9i')"><span class="tm-sym-cir"></span>9i</button>
        <button type="button" class="tm-club-toggle active" data-club="PW" aria-pressed="true" onclick="tmToggleClub('PW')"><span class="tm-sym-dia"></span>PW</button>
        <span style="color:#64748b; font-weight:400; font-size:11px;">(Tap to toggle)</span>
      </div>
      <div class="tm-cbar-wrap">
        <span class="tm-cbar-title">Ball Speed (m/s)</span>
        <div class="tm-cbar-scale">
          <div class="tm-cbar-grad"></div>
          <div class="tm-cbar-ticks"><span>0</span><span>10</span><span>20</span><span>30</span><span>40</span><span>50</span></div>
        </div>
      </div>
    </div>
    <div id="tm-mobile-stats"></div>
  </div>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_doc)


if __name__ == "__main__":
    df_all = load_and_aggregate_trackman_data(".")
    print(
        f"Loaded {len(df_all)} shots from {df_all['date'].nunique() if not df_all.empty else 0} session(s)."
    )

    if not df_all.empty:
        fig_t, fig_b, post_js, sess_opts = build_trackman_figures(df_all)
        html_file = "index.html"
        export_responsive_html(fig_t, fig_b, post_js, sess_opts, html_file)
        print(f"Saved to {html_file}")

        if platform.system() == "Darwin":
            subprocess.run(["open", html_file])
        elif platform.system() == "Windows":
            os.startfile(html_file)
        else:
            subprocess.run(["xdg-open", html_file])