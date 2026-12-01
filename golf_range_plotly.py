import json
import os
from pathlib import Path
import platform
import re
import subprocess
import webbrowser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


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

    # 数値列の安全な型変換（「トータル (yds)」を明示的に変換）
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

    # Club-type の確保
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


def plot_trackman_plotly(
    df,
    height_scale=1.0,
    launch_scale=0.6,
    min_peak_height=3,
    min_launch_angle=5,
    peak_height_samples=[3, 10, 20, 30],
    launch_angle_samples=[5, 10, 20, 30, 40],
):
    """Plotlyによる2段組インタラクティブ散布図"""
    if df.empty:
        print("DataFrame is empty.")
        return None, ""

    def get_club_symbol_and_label(club_name):
        label = normalize_club_label(club_name)
        if label == "D":
            return "square", "D"
        elif label == "7i":
            return "triangle-up", "7i"
        elif label == "9i":
            return "circle", "9i"
        elif label == "PW":
            return "diamond", "PW"
        return "circle", label

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "Carry & Peak Height",
            "Horiz. Launch Angle & Launch Angle",
        ),
    )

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

    # --- 散布図プロット ---
    unique_clubs = df["Club-type"].unique()
    colorbar_shown = False
    COLORMAP = "Turbo"

    carry_trace_indices = []
    total_trace_indices = []

    for club in unique_clubs:
        sub = df[df["Club-type"] == club]
        sym, _ = get_club_symbol_and_label(club)

        show_cbar = not colorbar_shown
        cbar_cfg = (
            dict(
                title=dict(
                    text="Ball Speed (m/s)",
                    side="right",
                    font=dict(size=13),
                ),
                thickness=15,
                x=1.02,
                len=0.85,
                y=0.5,
                yanchor="middle",
            )
            if show_cbar
            else None
        )

        # 1段目-A: キャリー (yds) トレース
        scatter_carry = go.Scatter(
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
                showscale=show_cbar,
                colorbar=cbar_cfg,
                line=dict(width=0.8, color="#222222"),
                opacity=0.85,
            ),
            name=f"Carry_{club}",
        )
        fig.add_trace(scatter_carry, row=1, col=1)
        carry_trace_indices.append(len(fig.data) - 1)

        # 1段目-B: トータル (yds) トレース
        scatter_total = go.Scatter(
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
                showscale=show_cbar,
                colorbar=cbar_cfg,
                line=dict(width=0.8, color="#222222"),
                opacity=0.85,
            ),
            name=f"Total_{club}",
        )
        fig.add_trace(scatter_total, row=1, col=1)
        total_trace_indices.append(len(fig.data) - 1)

        colorbar_shown = True

        # 2段目: 左右打出角
        scatter2 = go.Scatter(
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
        fig.add_trace(scatter2, row=2, col=1)

    # --- クラブ別 Max ハイライトトレース (D, 7i, 9i のみ / PWは除外) ---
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

        if not c_sub.empty and "キャリー (yds)" in c_sub.columns and not c_sub["キャリー (yds)"].dropna().empty:
            m_idx = c_sub["キャリー (yds)"].idxmax()
            init_y = float(c_sub.loc[m_idx, "キャリー (yds)"])
            init_x = int(c_sub.loc[m_idx, "global_shot_no"])
            init_vis = True
            init_txt = f"<b>[{c_key}] All-Time Max: {int(round(init_y))} yds</b>"

        fig.add_trace(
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
                    size=15,
                    color=m_cfg["star_color"],
                    line=dict(width=1.4, color="black"),
                ),
                hoverinfo="skip",
                showlegend=False,
                name=f"MaxHighlight_{c_key}",
            ),
            row=1,
            col=1,
        )
        max_trace_map[c_key] = len(fig.data) - 1

    # 最大値探索用リスト（D, 7i, 9i の判定用に正規化クラブ名も保持）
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

    # 中心線 (0度) — 赤実線
    fig.add_hline(
        y=0,
        line_dash="solid",
        line_color="red",
        line_width=1,
        row=2,
        col=1,
        layer="above",
    )

    # --- 各セッションの区切り破線 ＆ 90°回転日付背景テキスト ＆ 統計辞書作成 ---
    unique_dates = df["date"].unique()
    session_ranges = []
    session_dropdown_buttons = []
    session_meta = []
    daily_stats_dict = {}

    initial_xlim = [0, len(df) + 5]

    session_dropdown_buttons.append(
        dict(
            label="All Dates",
            method="relayout",
            args=[
                {"xaxis.range": initial_xlim, "xaxis2.range": initial_xlim}
            ],
        )
    )

    for i, date_str in enumerate(unique_dates):
        sub = df[df["date"] == date_str]
        start_x = int(sub["global_shot_no"].min())
        end_x = int(sub["global_shot_no"].max())
        s_range = [start_x - 1, end_x + 1]
        session_ranges.append(s_range)

        text_x = start_x - 0.2
        session_meta.append({"date": date_str, "x": text_x})

        session_dropdown_buttons.append(
            dict(
                label=f"{date_str} ({len(sub)} shots)",
                method="relayout",
                args=[{"xaxis.range": s_range, "xaxis2.range": s_range}],
            )
        )

        if i > 0:
            sep_x = start_x - 0.5
            fig.add_vline(
                x=sep_x,
                line_dash="dot",
                line_color="rgba(100, 100, 100, 0.6)",
                line_width=1.5,
                row=1,
                col=1,
            )
            fig.add_vline(
                x=sep_x,
                line_dash="dot",
                line_color="rgba(100, 100, 100, 0.6)",
                line_width=1.5,
                row=2,
                col=1,
            )

        # 統計サマリー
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

        fig.add_annotation(
            x=text_x,
            y=0.95,
            xref="x",
            yref="y domain",
            text=f"<b>{date_str}</b>",
            showarrow=False,
            textangle=-90,
            font=dict(size=18, color="rgba(160, 160, 160, 0.45)"),
            xanchor="left",
            yanchor="top",
        )
        fig.add_annotation(
            x=text_x,
            y=0.95,
            xref="x",
            yref="y2 domain",
            text=f"<b>{date_str}</b>",
            showarrow=False,
            textangle=-90,
            font=dict(size=18, color="rgba(160, 160, 160, 0.45)"),
            xanchor="left",
            yanchor="top",
        )

    # --- フローティング L / R テキスト ---
    fig.add_annotation(
        x=0.01,
        y=0.95,
        xref="x domain",
        yref="y2 domain",
        text="<b>L</b>",
        showarrow=False,
        font=dict(size=22, color="navy"),
        align="left",
    )
    fig.add_annotation(
        x=0.01,
        y=0.05,
        xref="x domain",
        yref="y2 domain",
        text="<b>R</b>",
        showarrow=False,
        font=dict(size=22, color="navy"),
        align="left",
    )

    # --- 凡例 (D, 7i, 9i, PW の順) ---
    club_priority = {
        "D": 0,
        "7i": 1,
        "9i": 2,
        "PW": 3,
    }

    seen_labels = set()
    legend_items = []
    for club in unique_clubs:
        sym, label = get_club_symbol_and_label(club)
        if label not in seen_labels:
            seen_labels.add(label)
            legend_items.append((club_priority.get(label, 99), sym, label))

    legend_items.sort(key=lambda x: x[0])

    for _, sym, label in legend_items:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    symbol=sym,
                    size=10,
                    color="rgba(0,0,0,0)",
                    line=dict(width=1.2, color="navy"),
                ),
                name=label,
                legendgroup="club_type",
                legendgrouptitle_text="<b>Club</b>",
                showlegend=True,
            )
        )

    for h in peak_height_samples:
        size_val = max(h, min_peak_height) * height_scale
        label_text = (
            f"≤ {min_peak_height} yds" if h <= min_peak_height else f"{h} yds"
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=size_val,
                    color="rgba(0,0,0,0)",
                    line=dict(width=1.2, color="navy"),
                ),
                name=label_text,
                legendgroup="peak_height",
                legendgrouptitle_text="<b>Peak Height</b>",
                showlegend=True,
            )
        )

    for a in launch_angle_samples:
        size_val = max(a, min_launch_angle) * launch_scale
        label_text = (
            f"≤ {min_launch_angle}°" if a <= min_launch_angle else f"{a}°"
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=size_val,
                    color="rgba(0,0,0,0)",
                    line=dict(width=1.2, color="navy"),
                ),
                name=label_text,
                legendgroup="launch_angle",
                legendgrouptitle_text="<b>Launch Angle</b>",
                showlegend=True,
            )
        )

    # 初期ylim: Driverが含まれる場合は260、含まれない場合は160
    has_driver_all = (df["club_norm"] == "D").any()
    initial_ymax = 260 if has_driver_all else 160

    fig.update_yaxes(
        title_text="Carry (yds)", range=[0, initial_ymax], fixedrange=True, row=1, col=1
    )
    fig.update_yaxes(
        title_text="Horiz. Launch Angle (deg)",
        range=[-35, 35],
        fixedrange=True,
        row=2,
        col=1,
    )
    fig.update_xaxes(
        title_text="Total Shot # (Horizontal Pan/Zoom Enabled)",
        range=initial_xlim,
        row=2,
        col=1,
    )

    # --- ボタン ＆ ドロップダウン設定 ---
    updatemenus = [
        dict(
            type="buttons",
            direction="right",
            x=0.01,
            y=1.13,
            xanchor="left",
            yanchor="top",
            pad=dict(r=4, t=6),
            buttons=[
                dict(label="<<", method="skip"),
                dict(label="<", method="skip"),
                dict(label=">", method="skip"),
                dict(label=">>", method="skip"),
                dict(label="+", method="skip"),
                dict(label="-", method="skip"),
            ],
        ),
        dict(
            type="buttons",
            direction="right",
            x=0.23,
            y=1.13,
            xanchor="left",
            yanchor="top",
            pad=dict(r=4, t=6),
            active=0,
            buttons=[
                dict(label="Carry", method="skip"),
                dict(label="Total", method="skip"),
            ],
        ),
        dict(
            type="buttons",
            direction="right",
            x=0.38,
            y=1.13,
            xanchor="left",
            yanchor="top",
            pad=dict(r=4, t=6),
            buttons=[
                dict(label="Pan", method="relayout", args=["dragmode", "pan"]),
                dict(label="Zoom", method="relayout", args=["dragmode", "zoom"]),
                dict(
                    label="Reset",
                    method="relayout",
                    args=[{"xaxis.range": initial_xlim, "xaxis2.range": initial_xlim}],
                ),
            ],
        ),
        dict(
            type="dropdown",
            direction="down",
            x=0.58,
            y=1.13,
            xanchor="left",
            yanchor="top",
            pad=dict(r=6, t=6),
            buttons=session_dropdown_buttons,
        ),
    ]

    fig.update_layout(
        title=dict(
            text="TrackMan All Session Analysis",
            font=dict(size=18),
            y=0.98,
        ),
        height=820,
        dragmode="pan",
        updatemenus=updatemenus,
        template="plotly_white",
        showlegend=True,
        legend=dict(
            x=1.08,
            y=0.5,
            yanchor="middle",
            title_font_size=12,
            bordercolor="rgba(0,0,0,0.1)",
            borderwidth=1,
        ),
        margin=dict(t=120, b=60, l=80, r=170),
    )

    # 永続的なグローバルイベントリスナー ＆ クラブ別Max更新 ＆ 動的ylim調整スクリプト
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

        var currentDistMode = 'carry'; // 'carry' or 'total'

        function updateDropdownLabel(gd, targetRange) {{
            if (!gd || !gd._fullLayout || !gd._fullLayout.xaxis) return;
            var curX0 = targetRange ? targetRange[0] : gd._fullLayout.xaxis.range[0];
            var curX1 = targetRange ? targetRange[1] : gd._fullLayout.xaxis.range[1];
            var curSpan = curX1 - curX0;
            var curCenter = (curX0 + curX1) / 2;

            var activeLabel = "All Dates";
            if (curSpan < totalShots * 0.7) {{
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
                if (sessionMeta[closestIdx]) {{
                    var matched = dailyStats[sessionMeta[closestIdx].date];
                    var shotCountMatch = matched ? matched.match(/Total (\\d+) shots/) : null;
                    var countStr = shotCountMatch ? " (" + shotCountMatch[1] + " shots)" : "";
                    activeLabel = sessionMeta[closestIdx].date + countStr;
                }}
            }}

            var menus = gd.querySelectorAll('.updatemenu-container g.updatemenu-header-group text, .updatemenu-container g.updatemenu-button text');
            menus.forEach(function(t) {{
                if (t.textContent.indexOf('shots') !== -1 || t.textContent.indexOf('All Dates') !== -1 || t.textContent.indexOf('202') !== -1) {{
                    t.textContent = activeLabel;
                }}
            }});
        }}

        // --- D, 7i, 9i それぞれの画面内最大値を更新 ＋ Driver有無によるylim自動調整 ---
        function updateVisibleMaxDist(gd, targetRange) {{
            if (!gd || !gd._fullLayout || !gd._fullLayout.xaxis) return;
            var curX0 = targetRange ? targetRange[0] : gd._fullLayout.xaxis.range[0];
            var curX1 = targetRange ? targetRange[1] : gd._fullLayout.xaxis.range[1];
            var curSpan = curX1 - curX0;
            var isDefault = (curSpan >= totalShots * 0.7);
            var modeKey = currentDistMode;

            var targetClubs = ['D', '7i', '9i'];
            var bestByClub = {{
                'D': {{ val: -Infinity, shot: null }},
                '7i': {{ val: -Infinity, shot: null }},
                '9i': {{ val: -Infinity, shot: null }}
            }};
            var hasDriverInView = false;

            for (var i = 0; i < shotDistList.length; i++) {{
                var s = shotDistList[i];
                if (s.x >= curX0 && s.x <= curX1) {{
                    if (s.club === 'D') {{
                        hasDriverInView = true;
                    }}
                    if (bestByClub.hasOwnProperty(s.club)) {{
                        var val = s[modeKey];
                        if (val !== null && val !== undefined && !isNaN(val) && val > bestByClub[s.club].val) {{
                            bestByClub[s.club].val = val;
                            bestByClub[s.club].shot = s;
                        }}
                    }}
                }}
            }}

            // Driverが画面内に含まれないときは ylim max を 160 に、含まれるときは 260 に調整
            var targetYMax = hasDriverInView ? 260 : 160;
            var currentYRange = gd._fullLayout.yaxis ? gd._fullLayout.yaxis.range : null;
            if (!currentYRange || Math.abs(currentYRange[1] - targetYMax) > 0.5) {{
                Plotly.relayout(gd, {{
                    'yaxis.range': [0, targetYMax]
                }});
            }}

            targetClubs.forEach(function(clubKey) {{
                var traceIdx = maxTraceMap[clubKey];
                if (traceIdx === undefined) return;

                var best = bestByClub[clubKey];
                if (best.shot && best.val > -Infinity) {{
                    var labelText = isDefault ?
                        ("<b>[" + clubKey + "] All-Time Max: " + Math.round(best.val) + " yds</b>") :
                        ("<b>[" + clubKey + "] Max: " + Math.round(best.val) + " yds</b>");

                    Plotly.restyle(gd, {{
                        'x': [[best.shot.x]],
                        'y': [[best.val]],
                        'text': [[labelText]],
                        'visible': true
                    }}, [traceIdx]);
                }} else {{
                    Plotly.restyle(gd, {{ 'visible': false }}, [traceIdx]);
                }}
            }});
        }}

        function switchDistanceMode(gd, mode) {{
            if (mode === currentDistMode) return;
            currentDistMode = mode;

            var showCarry = (mode === 'carry');
            var yTitle = showCarry ? "Carry (yds)" : "Total (yds)";
            var subTitle = showCarry ? "Carry & Peak Height" : "Total & Peak Height";

            Plotly.restyle(gd, {{ 'visible': showCarry }}, carryTraceIndices)
            .then(function() {{
                return Plotly.restyle(gd, {{ 'visible': !showCarry }}, totalTraceIndices);
            }})
            .then(function() {{
                return Plotly.relayout(gd, {{
                    'yaxis.title.text': yTitle,
                    'annotations[0].text': subTitle
                }});
            }})
            .then(function() {{
                updateVisibleMaxDist(gd);
            }});
        }}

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
            lastMouseX = e.clientX;
            lastMouseY = e.clientY;

            var gd = document.getElementsByClassName('plotly-graph-div')[0];
            if (!gd || !gd._fullLayout || !gd._fullLayout.xaxis) return;

            var rect = gd.getBoundingClientRect();
            var fl = gd._fullLayout;
            var mousePixelX = e.clientX - rect.left - fl.xaxis._offset;
            var mousePixelY = e.clientY - rect.top;

            if (mousePixelX < 0 || mousePixelX > fl.xaxis._length) {{
                hideSessionTooltip();
                return;
            }}

            var inRow1 = (mousePixelY >= fl.yaxis._offset && mousePixelY <= fl.yaxis._offset + fl.yaxis._length);
            var inRow2 = (mousePixelY >= fl.yaxis2._offset && mousePixelY <= fl.yaxis2._offset + fl.yaxis2._length);

            if (!inRow1 && !inRow2) {{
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
                // すでに表示中の日付と同じなら位置だけ追従
                if (activeDate === matchedDate && tooltip.style.display === 'block') {{
                    positionTooltip(e.clientX, e.clientY);
                    return;
                }}
                // すでに同じ日付の5秒カウントダウン中ならタイマー維持
                if (pendingDate === matchedDate && hoverTimer !== null) {{
                    return;
                }}
                // 別の日付に移った場合はリセットして新しく5秒タイマー開始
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

        document.addEventListener('click', function(e) {{
            var item = e.target.closest('g.updatemenu-item-group, g.updatemenu-button, .updatemenu-button');
            if (!item) return;
            var textEl = item.querySelector('text') || item;
            var txt = (textEl.textContent || '').trim();

            var gd = document.getElementsByClassName('plotly-graph-div')[0];
            if (!gd || !gd._fullLayout || !gd._fullLayout.xaxis) return;

            if (txt === 'Carry' || txt === 'Total') {{
                e.preventDefault();
                e.stopPropagation();
                switchDistanceMode(gd, txt.toLowerCase());
                return;
            }}

            if (['<<', '<', '>', '>>', '+', '-'].indexOf(txt) === -1) return;

            e.preventDefault();
            e.stopPropagation();

            var curX = gd._fullLayout.xaxis.range;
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

            if (txt === '<<') {{
                target = sessionRanges[0];
            }} else if (txt === '>>') {{
                target = sessionRanges[sessionRanges.length - 1];
            }} else if (txt === '>') {{
                if (isDefault) {{
                    target = sessionRanges[0];
                }} else {{
                    var nextIdx = Math.min(sessionRanges.length - 1, closestIdx + 1);
                    target = sessionRanges[nextIdx];
                }}
            }} else if (txt === '<') {{
                if (isDefault) {{
                    target = sessionRanges[sessionRanges.length - 1];
                }} else {{
                    var prevIdx = Math.max(0, closestIdx - 1);
                    target = sessionRanges[prevIdx];
                }}
            }} else if (txt === '+') {{
                var newSpan = Math.max(4, curSpan / 2);
                target = [curCenter - newSpan / 2, curCenter + newSpan / 2];
            }} else if (txt === '-') {{
                var newSpan = curSpan * 2;
                if (newSpan >= totalShots) {{
                    target = [0, totalShots];
                }} else {{
                    target = [Math.max(0, curCenter - newSpan / 2), Math.min(totalShots, curCenter + newSpan / 2)];
                }}
            }}

            if (target) {{
                Plotly.relayout(gd, {{
                    'xaxis.range': target,
                    'xaxis2.range': target
                }}).then(function() {{
                    updateDropdownLabel(gd, target);
                    updateVisibleMaxDist(gd, target);
                }});
            }}
        }}, true);

        window.addEventListener('load', function() {{
            var gd = document.getElementsByClassName('plotly-graph-div')[0];
            if (gd && gd.on) {{
                var relayoutTimer = null;
                gd.on('plotly_relayout', function(eventdata) {{
                    clearTimeout(relayoutTimer);
                    relayoutTimer = setTimeout(function() {{
                        updateDropdownLabel(gd);
                        updateVisibleMaxDist(gd);
                    }}, 60);
                }});
            }}
        }});
    }})();
    """

    return fig, post_script


if __name__ == "__main__":
    df_all = load_and_aggregate_trackman_data(".")
    print(
        f"Loaded {len(df_all)} shots from {df_all['date'].nunique() if not df_all.empty else 0} session(s)."
    )

    if not df_all.empty:
        fig, post_js = plot_trackman_plotly(df_all)
        html_file = "index.html"
        fig.write_html(html_file, post_script=post_js)
        print(f"Saved to {html_file}")

        if platform.system() == "Darwin":
            subprocess.run(["open", html_file])
        elif platform.system() == "Windows":
            os.startfile(html_file)
        else:
            subprocess.run(["xdg-open", html_file])