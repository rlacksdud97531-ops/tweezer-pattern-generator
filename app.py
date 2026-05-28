"""
app.py  —  Tweezer Input Pattern Generator (Streamlit)

실행 방법:
    streamlit run app.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # GUI 없이 렌더링

import streamlit as st
from PIL import Image
import io

# ─────────────────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tweezer Pattern Generator",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Tweezer Input Pattern Generator")
st.markdown("GS 알고리즘에 넣을 **Input 패턴**을 생성하고 저장합니다.")
st.divider()


# ─────────────────────────────────────────────────────
# 핵심 함수
# ─────────────────────────────────────────────────────
IMAGE_SIZE = (1080, 1920)

def place_spot(image, cx, cy, radius):
    h, w = image.shape
    y_grid, x_grid = np.ogrid[:h, :w]
    dist = np.sqrt((x_grid - cx)**2 + (y_grid - cy)**2)
    image += np.exp(-dist**2 / (2 * (radius / 2)**2))
    return image


def make_square_array(rows, cols, spacing, radius):
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    h, w  = IMAGE_SIZE
    start_x = w // 2 - (cols - 1) * spacing // 2
    start_y = h // 2 - (rows - 1) * spacing // 2
    positions = []
    for i in range(rows):
        for j in range(cols):
            cx = start_x + j * spacing
            cy = start_y + i * spacing
            positions.append((cx, cy))
            place_spot(image, cx, cy, radius)
    return image / image.max(), positions


def make_triangular_array(rows, cols, spacing, radius):
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    h, w  = IMAGE_SIZE
    start_x = w // 2 - (cols - 1) * spacing // 2
    row_h   = int(spacing * np.sqrt(3) / 2)
    start_y = h // 2 - (rows - 1) * row_h // 2
    positions = []
    for i in range(rows):
        offset = spacing // 2 if i % 2 == 1 else 0
        for j in range(cols):
            cx = start_x + j * spacing + offset
            cy = start_y + i * row_h
            positions.append((cx, cy))
            place_spot(image, cx, cy, radius)
    return image / image.max(), positions


def make_honeycomb_array(rings, spacing, radius):
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    h, w  = IMAGE_SIZE
    cx0, cy0 = w // 2, h // 2
    positions = [(cx0, cy0)]
    place_spot(image, cx0, cy0, radius)
    for ring in range(1, rings + 1):
        for direction in range(6):
            angle = np.radians(direction * 60)
            dx = int(round(np.cos(angle) * spacing * ring))
            dy = int(round(np.sin(angle) * spacing * ring))
            for step in range(ring):
                move_angle = np.radians((direction + 2) * 60)
                sx = int(round(np.cos(move_angle) * spacing * step))
                sy = int(round(np.sin(move_angle) * spacing * step))
                cx = cx0 + dx + sx
                cy = cy0 + dy + sy
                positions.append((cx, cy))
                place_spot(image, cx, cy, radius)
    return image / image.max(), positions


def make_custom_array(positions_list, radius):
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    for (cx, cy) in positions_list:
        place_spot(image, cx, cy, radius)
    if image.max() > 0:
        image = image / image.max()
    return image, positions_list


# ─────────────────────────────────────────────────────
# 이미지 → PNG 바이트 변환 (다운로드용)
# ─────────────────────────────────────────────────────
def image_to_png_bytes(image, cmap="gray"):
    """numpy 2D 배열 → PNG bytes"""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
    ax.axis("off")
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def render_preview(image, title):
    """전체 + 중앙 확대 미리보기 Figure 반환"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), dpi=100)
    h, w = image.shape

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"{title}  —  Full", fontsize=12)
    axes[0].axis("off")

    margin = 220
    crop = image[
        max(0, h//2 - margin) : min(h, h//2 + margin),
        max(0, w//2 - margin) : min(w, w//2 + margin),
    ]
    axes[1].imshow(crop, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title(f"{title}  —  Center Zoom", fontsize=12)
    axes[1].axis("off")

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────
# 사이드바: 패턴 선택 & 파라미터
# ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    pattern_type = st.selectbox(
        "Array Type",
        ["Square", "Triangular", "Honeycomb", "Custom"],
        index=0,
    )

    st.subheader("Spot")
    spot_radius = st.slider("Spot radius (px)", 2, 20, 6)

    st.subheader("Array parameters")

    if pattern_type == "Square":
        rows    = st.slider("Rows",    1, 10, 5)
        cols    = st.slider("Cols",    1, 10, 5)
        spacing = st.slider("Spacing (px)", 30, 200, 80)

    elif pattern_type == "Triangular":
        rows    = st.slider("Rows",    1, 10, 5)
        cols    = st.slider("Cols",    1, 10, 5)
        spacing = st.slider("Spacing (px)", 30, 200, 80)

    elif pattern_type == "Honeycomb":
        rings   = st.slider("Rings", 1, 6, 3)
        spacing = st.slider("Spacing (px)", 30, 200, 80)

    else:  # Custom
        st.markdown("**Enter trap coordinates (x, y):**")
        st.caption("One coordinate per line  →  e.g.  960, 540")
        coord_text = st.text_area(
            "Coordinates",
            value="860, 440\n860, 520\n860, 600\n860, 680\n940, 680\n1020, 680",
            height=180,
        )

    st.divider()
    generate_btn = st.button("✨ Generate Pattern", use_container_width=True, type="primary")


# ─────────────────────────────────────────────────────
# 메인: 생성 & 표시
# ─────────────────────────────────────────────────────
if generate_btn:

    with st.spinner("Generating pattern..."):

        if pattern_type == "Square":
            image, positions = make_square_array(rows, cols, spacing, spot_radius)
            title = f"Square Array  ({rows}×{cols})"
            fname = f"input_square_{rows}x{cols}_sp{spacing}.png"

        elif pattern_type == "Triangular":
            image, positions = make_triangular_array(rows, cols, spacing, spot_radius)
            title = f"Triangular Array  ({rows}×{cols})"
            fname = f"input_triangular_{rows}x{cols}_sp{spacing}.png"

        elif pattern_type == "Honeycomb":
            image, positions = make_honeycomb_array(rings, spacing, spot_radius)
            title = f"Honeycomb Array  (rings={rings})"
            fname = f"input_honeycomb_rings{rings}_sp{spacing}.png"

        else:  # Custom
            raw_lines = coord_text.strip().splitlines()
            positions = []
            parse_errors = []
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.replace(";", ",").split(",")
                if len(parts) != 2:
                    parse_errors.append(line)
                    continue
                try:
                    cx, cy = int(parts[0].strip()), int(parts[1].strip())
                    positions.append((cx, cy))
                except ValueError:
                    parse_errors.append(line)

            if parse_errors:
                st.warning(f"Skipped invalid lines: {parse_errors}")

            if not positions:
                st.error("No valid coordinates found. Please check your input.")
                st.stop()

            image, positions = make_custom_array(positions, spot_radius)
            title = f"Custom Array  ({len(positions)} traps)"
            fname = "input_custom.png"

    # ── 결과 표시 ──────────────────────────────────
    st.subheader(f"📊 {title}")

    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.metric("Number of traps", len(positions))
    col_info2.metric("Image size", f"{IMAGE_SIZE[1]} × {IMAGE_SIZE[0]} px")
    col_info3.metric("Spot radius", f"{spot_radius} px")

    fig = render_preview(image, title)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ── 저장 버튼 ──────────────────────────────────
    st.divider()
    st.subheader("💾 Save Image")

    col_dl1, col_dl2 = st.columns(2)

    # 회색조 PNG (GS 입력용)
    png_gray = image_to_png_bytes(image, cmap="gray")
    col_dl1.download_button(
        label="⬇️ Download (Grayscale, for GS input)",
        data=png_gray,
        file_name=fname,
        mime="image/png",
        use_container_width=True,
    )

    # 히트맵 PNG (시각화용)
    png_hot = image_to_png_bytes(image, cmap="hot")
    col_dl2.download_button(
        label="⬇️ Download (Heatmap, for visualization)",
        data=png_hot,
        file_name=fname.replace(".png", "_heatmap.png"),
        mime="image/png",
        use_container_width=True,
    )

    # ── 좌표 목록 ──────────────────────────────────
    with st.expander("📋 Show trap coordinates"):
        coord_str = "\n".join([f"({cx}, {cy})" for cx, cy in positions])
        st.code(coord_str, language="text")

else:
    # 첫 화면 안내
    st.info(
        "👈  왼쪽 사이드바에서 배열 종류와 파라미터를 설정한 뒤\n"
        "**✨ Generate Pattern** 버튼을 누르세요.",
        icon="ℹ️",
    )

    st.markdown("""
    ### 사용 가능한 패턴

    | 패턴 | 설명 |
    |------|------|
    | **Square** | 정사각형 격자 배열 |
    | **Triangular** | 삼각형 격자 배열 |
    | **Honeycomb** | 육각형(벌집) 배열 |
    | **Custom** | 좌표 직접 입력 |

    ---
    생성된 이미지는 **GS 알고리즘의 Input (target_intensity)** 으로 사용됩니다.
    """)
