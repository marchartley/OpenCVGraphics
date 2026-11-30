"""Display a rotating cube textured with live webcam video."""

from datetime import datetime
from math import cos, sin
from time import perf_counter

import cv2
import numpy as np

from Graphics import Graphic, SceneRender
from MouseManager import MouseManager


VERTICES = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
], dtype=float)
FACES = (
    (0, 3, 2, 1), (5, 6, 7, 4),
    (4, 7, 3, 0), (1, 2, 6, 5),
    (4, 0, 1, 5), (3, 7, 6, 2),
)
EFFECTS = ("Raw", "Sketch", "Cartoon")


class OrbitMouse(MouseManager):
    def __init__(self, window_name):
        self.dragging = False
        self.drag_delta = (0, 0)
        super().__init__(window_name)

    def _mouse_event_handler(self, event, x, y, flags, param):
        previous_x, previous_y = self.get_pos()
        super()._mouse_event_handler(event, x, y, flags, param)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.position = (x, y)
            self.dragging = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            dx, dy = self.drag_delta
            self.drag_delta = (dx + x - previous_x, dy + y - previous_y)

    def consume_drag(self):
        delta = self.drag_delta
        self.drag_delta = (0, 0)
        return delta


def camera_texture(frame, effect):
    """Prepare a square texture and apply the selected Graphic effect."""
    height, width = frame.shape[:2]
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    texture = cv2.resize(frame[top:top + side, left:left + side], (256, 256))
    if effect == "Raw":
        return texture

    graphic = Graphic(texture)
    if effect == "Sketch":
        graphic.apply_sketch_effect()
    else:
        graphic.apply_cartoon_effect()
    return cv2.cvtColor(graphic.get_image(), cv2.COLOR_BGRA2BGR)


def draw_cube(layer, outline, pitch, yaw, texture):
    """Project the cube and draw its textured faces and visible edges."""
    rotate_x = np.array([
        [1, 0, 0],
        [0, cos(pitch), -sin(pitch)],
        [0, sin(pitch), cos(pitch)],
    ])
    rotate_y = np.array([
        [cos(yaw), 0, sin(yaw)],
        [0, 1, 0],
        [-sin(yaw), 0, cos(yaw)],
    ])
    V = np.array(VERTICES).copy()
    V = V * 0.5 + (1.0, 0.0, 0.0) # Scale and small translation to rotate around Z
    vertices = V @ (rotate_y @ rotate_x).T + (0, 0, 5)
    size = layer.width()
    projected = size / 2 + size * vertices[:, :2] / vertices[:, 2:3]

    last_y, last_x = np.array(texture.shape[:2]) - 1
    corners = np.float32([[0, 0], [0, last_y], [last_x, last_y], [last_x, 0]])

    image = layer.get_image()
    image.fill(0)
    mask = np.zeros((size, size), dtype=np.uint8)
    shift = 4
    points = np.rint(projected * (1 << shift)).astype(np.int32)
    visible_edges = set()
    for face in FACES:
        indices = list(face)
        a, b, c, _ = vertices[indices]
        normal = np.cross(b - a, c - a)
        if normal @ a >= 0:
            continue

        quad = projected[indices].astype(np.float32)
        transform = cv2.getPerspectiveTransform(corners, quad)
        warped = cv2.warpPerspective(texture, transform, (size, size),
                                     borderMode=cv2.BORDER_REPLICATE)
        mask.fill(0)
        cv2.fillConvexPoly(mask, points[indices], 255, cv2.LINE_AA, shift)
        # Shade by orientation so adjacent faces stay distinct.
        brightness = 0.65 + 0.35 * max(0, -normal[2] / np.linalg.norm(normal))
        visible = mask >= image[:, :, 3]
        visible &= mask > 0
        image[visible, :3] = warped[visible] * brightness
        np.maximum(image[:, :, 3], mask, out=image[:, :, 3])

        for start, end in zip(face, face[1:] + face[:1]):
            visible_edges.add((min(start, end), max(start, end)))

    mask.fill(0)
    for start, end in sorted(visible_edges):
        cv2.line(mask, points[start], points[end], 255, 2, cv2.LINE_AA, shift)
    outline.get_image()[:, :, 3] = mask


def make_label(text, width, font_size):
    label = Graphic((width, 42))
    label.fill((25, 20, 16, 210))
    label.draw_text(text, (12, 6), "Hollster.ttf", font_size, (255, 255, 255))
    return label


def save_snapshot(image):
    filename = datetime.now().strftime("cube-%Y%m%d-%H%M%S-%f.png")
    try:
        saved = cv2.imwrite(filename, image)
    except cv2.error:
        saved = False
    print(f"Saved {filename}" if saved else f"Could not save {filename}.")


def main():
    width, height = 640, 480
    size = 320
    scene = SceneRender((width, height))
    background = Graphic((width, height))
    background.fill((35, 28, 22))
    cube = Graphic((size, size))
    outline = Graphic((size, size))
    outline.fill((0, 0, 255, 0))
    cube_position = ((width - size) // 2, (height - size) // 2)
    title = make_label("3D webcam cube", 136, 24)
    effect_labels = {
        effect: make_label(f"Texture style  |  {effect}", 164, 20)
        for effect in EFFECTS
    }
    preview_label = make_label("Original camera", 144, 20)
    footer = make_label("1 Raw   2 Sketch   3 Cartoon   |   Drag to rotate   |   S Save PNG   |   Q or Esc Quit",
                        width - 32, 20)

    camera = cv2.VideoCapture(0)
    window = "OpenCVGraphics 3D"
    window_shown = False
    try:
        if not camera.isOpened():
            raise SystemExit("Could not open webcam at camera index 0.")

        mouse = OrbitMouse(window)
        window_shown = True
        previous_time = perf_counter()
        pitch, yaw = 0.35, 0.45
        effect = EFFECTS[0]
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Could not read a frame from the webcam.")

            now = perf_counter()
            elapsed = now - previous_time
            previous_time = now
            dx, dy = mouse.consume_drag()
            pitch += dy * 0.01
            yaw += dx * 0.01
            if not mouse.dragging:
                pitch += elapsed * 0.65
                yaw += elapsed * 0.9

            draw_cube(cube, outline, pitch, yaw, camera_texture(frame, effect))
            preview_height, preview_width = frame.shape[:2]
            scale = min(144 / preview_width, 108 / preview_height)
            preview_size = (max(1, round(preview_width * scale)),
                            max(1, round(preview_height * scale)))
            preview = cv2.resize(frame, preview_size, interpolation=cv2.INTER_AREA)
            preview_x = width - 16 - 144

            scene.clear()
            scene.add_layer(background)
            scene.add_layer(cube, cube_position)
            scene.add_layer(outline, cube_position)
            scene.add_layer(title, (16, 16))
            scene.add_layer(effect_labels[effect], (16, 62))
            scene.add_layer(preview_label, (preview_x, 16))
            scene.add_layer(preview, (preview_x + (144 - preview_size[0]) // 2, 62))
            scene.add_layer(footer, (width - footer.width() - 16, height - footer.height() - 16))

            image = scene.get_image()
            cv2.imshow(window, image)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("3"):
                effect = EFFECTS[key - ord("1")]
            if key == ord("s"):
                save_snapshot(image)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        if window_shown:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
