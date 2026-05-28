"""
generate_input_pattern.py

GS 알고리즘에 넣을 Input 패턴 (원하는 트위저 배열) 생성기
- 정사각형 배열 (Square array)
- 삼각형 배열 (Triangular array)
- 육각형 배열 (Honeycomb array)
- 커스텀 배열 (Custom array)
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ──────────────────────────────────────────
# 기본 설정
# ──────────────────────────────────────────
IMAGE_SIZE  = (1080, 1920)   # SLM 해상도 (HOLOEYE PLUTO 기준)
SPOT_RADIUS = 5              # 트위저 점 크기 (픽셀)
SAVE_DIR    = os.path.dirname(os.path.abspath(__file__))


# ──────────────────────────────────────────
# 핵심 함수: 특정 위치에 가우시안 점 찍기
# ──────────────────────────────────────────
def place_spot(image, cx, cy, radius=SPOT_RADIUS):
    """
    이미지의 (cx, cy) 위치에 가우시안 형태의 밝은 점을 추가합니다.
    cx: 열 방향 중심 (x)
    cy: 행 방향 중심 (y)
    """
    h, w = image.shape
    y_grid, x_grid = np.ogrid[:h, :w]
    dist = np.sqrt((x_grid - cx)**2 + (y_grid - cy)**2)
    spot = np.exp(-dist**2 / (2 * (radius / 2)**2))
    image += spot
    return image


# ──────────────────────────────────────────
# 패턴 1: 정사각형 배열 (Square array)
# ──────────────────────────────────────────
def make_square_array(rows=5, cols=5, spacing=80):
    """
    rows    : 행 개수
    cols    : 열 개수
    spacing : 트위저 간격 (픽셀)
    """
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    h, w  = IMAGE_SIZE

    # 배열 전체를 이미지 중앙에 배치
    start_x = w // 2 - (cols - 1) * spacing // 2
    start_y = h // 2 - (rows - 1) * spacing // 2

    positions = []
    for i in range(rows):
        for j in range(cols):
            cx = start_x + j * spacing
            cy = start_y + i * spacing
            positions.append((cx, cy))
            place_spot(image, cx, cy)

    # 0~1 정규화
    image = image / image.max()
    return image, positions


# ──────────────────────────────────────────
# 패턴 2: 삼각형 배열 (Triangular array)
# ──────────────────────────────────────────
def make_triangular_array(rows=5, cols=5, spacing=80):
    """
    홀수 행은 반 칸씩 오프셋을 줘서 삼각형 격자를 만듭니다.
    """
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    h, w  = IMAGE_SIZE

    start_x = w // 2 - (cols - 1) * spacing // 2
    start_y = h // 2 - (rows - 1) * int(spacing * np.sqrt(3) / 2) // 2
    row_h   = int(spacing * np.sqrt(3) / 2)

    positions = []
    for i in range(rows):
        offset = spacing // 2 if i % 2 == 1 else 0
        for j in range(cols):
            cx = start_x + j * spacing + offset
            cy = start_y + i * row_h
            positions.append((cx, cy))
            place_spot(image, cx, cy)

    image = image / image.max()
    return image, positions


# ──────────────────────────────────────────
# 패턴 3: 육각형(허니컴) 배열 (Honeycomb)
# ──────────────────────────────────────────
def make_honeycomb_array(rings=2, spacing=80):
    """
    rings   : 중심으로부터 몇 겹의 고리를 만들지
    spacing : 트위저 간격 (픽셀)
    """
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    h, w  = IMAGE_SIZE
    cx0, cy0 = w // 2, h // 2

    positions = [(cx0, cy0)]
    place_spot(image, cx0, cy0)

    for ring in range(1, rings + 1):
        # 6방향 단위 벡터 (60도 간격)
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
                place_spot(image, cx, cy)

    image = image / image.max()
    return image, positions


# ──────────────────────────────────────────
# 패턴 4: 커스텀 배열 (원하는 위치 직접 지정)
# ──────────────────────────────────────────
def make_custom_array(positions_list):
    """
    positions_list: [(x1,y1), (x2,y2), ...] 형태로 좌표 직접 입력
    예) [(960, 400), (960, 540), (960, 680)]  ← 세로로 3개
    """
    image = np.zeros(IMAGE_SIZE, dtype=np.float64)
    for (cx, cy) in positions_list:
        place_spot(image, cx, cy)
    image = image / image.max()
    return image, positions_list


# ──────────────────────────────────────────
# 시각화 및 저장
# ──────────────────────────────────────────
def show_and_save(image, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full image
    axes[0].imshow(image, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f"{title} (Full)", fontsize=13)
    axes[0].axis('off')

    # Center crop
    h, w = image.shape
    crop = image[h//2 - 200 : h//2 + 200, w//2 - 200 : w//2 + 200]
    axes[1].imshow(crop, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title(f"{title} (Center Zoom)", fontsize=13)
    axes[1].axis('off')

    plt.suptitle(title, fontsize=15, fontweight='bold')
    plt.tight_layout()

    save_path = os.path.join(SAVE_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.show()


# ──────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 50)
    print("   Tweezer Input Pattern Generator")
    print("=" * 50)

    # 1. 정사각형 배열
    img_sq, pos_sq = make_square_array(rows=5, cols=5, spacing=80)
    show_and_save(img_sq, "Square Array (5x5)", "input_square.png")
    print(f"  -> Tweezers: {len(pos_sq)}")

    # 2. Triangular array
    img_tri, pos_tri = make_triangular_array(rows=5, cols=5, spacing=80)
    show_and_save(img_tri, "Triangular Array (5x5)", "input_triangular.png")
    print(f"  -> Tweezers: {len(pos_tri)}")

    # 3. Honeycomb array
    img_hex, pos_hex = make_honeycomb_array(rings=3, spacing=80)
    show_and_save(img_hex, "Honeycomb Array (rings=3)", "input_honeycomb.png")
    print(f"  -> Tweezers: {len(pos_hex)}")

    # 4. Custom array (example: 'L' shape)
    custom_pos = [
        (860, 440), (860, 520), (860, 600), (860, 680),   # vertical line
        (940, 680), (1020, 680),                           # horizontal line
    ]
    img_custom, pos_custom = make_custom_array(custom_pos)
    show_and_save(img_custom, "Custom Array ('L' shape)", "input_custom.png")
    print(f"  -> Tweezers: {len(pos_custom)}")

    print("\nAll patterns generated!")
    print(f"Saved in: {SAVE_DIR}")
