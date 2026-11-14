// The photo viewer: the photo fills the screen; zoom with the mouse wheel or two fingers,
// drag to pan, double click (or double tap) to go back to the whole photo.

const MAX_ZOOM = 5;

export class PhotoViewer {
  constructor(root) {
    this.root = root;
    this.img = root.querySelector(".photo-img");
    this.blur = root.querySelector(".photo-blur");
    this.pointers = new Map(); // active fingers / mouse: id -> {x, y}
    this.reset();

    root.addEventListener("wheel", (e) => this.onWheel(e), { passive: false });
    root.addEventListener("pointerdown", (e) => this.onDown(e));
    root.addEventListener("pointermove", (e) => this.onMove(e));
    root.addEventListener("pointerup", (e) => this.onUp(e));
    root.addEventListener("pointercancel", (e) => this.onUp(e));
    root.addEventListener("dblclick", () => this.reset());
    window.addEventListener("resize", () => this.reset());
  }

  /** Show a new photo (its URL), whole and centred. */
  show(url) {
    this.img.src = url;
    this.blur.style.backgroundImage = `url("${url}")`;
    this.reset();
  }

  reset() {
    this.scale = 1;
    this.x = 0; // shift of the photo centre from the screen centre, in pixels
    this.y = 0;
    this.apply();
  }

  // The photo is a square of side = screen height, centred; scale and shift move it.
  apply() {
    const side = window.innerHeight;
    // keep the photo on the screen: it may not be dragged further than its own edge
    const limitX = Math.max(0, (side * this.scale - window.innerWidth) / 2);
    const limitY = (side * this.scale - window.innerHeight) / 2;
    this.x = clamp(this.x, -limitX, limitX);
    this.y = clamp(this.y, -limitY, limitY);
    const left = -side * this.scale / 2 + this.x;
    const top = -side * this.scale / 2 + this.y;
    this.img.style.transform = `translate(${left}px, ${top}px) scale(${this.scale})`;
  }

  /** Zoom by a factor, keeping the screen point (cx, cy) still. */
  zoomAt(factor, cx, cy) {
    const scale = clamp(this.scale * factor, 1, MAX_ZOOM);
    const real = scale / this.scale;
    // the point under the cursor, relative to the photo centre, grows with the zoom
    const px = cx - window.innerWidth / 2 - this.x;
    const py = cy - window.innerHeight / 2 - this.y;
    this.x -= px * (real - 1);
    this.y -= py * (real - 1);
    this.scale = scale;
    this.apply();
  }

  onWheel(e) {
    e.preventDefault();
    this.zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY);
  }

  onDown(e) {
    this.root.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.root.classList.add("dragging");
  }

  onMove(e) {
    const last = this.pointers.get(e.pointerId);
    if (!last) return;
    if (this.pointers.size === 1) {
      // one pointer: pan
      this.x += e.clientX - last.x;
      this.y += e.clientY - last.y;
      this.apply();
    } else if (this.pointers.size === 2) {
      // two fingers: pinch zoom around their middle
      const [a, b] = [...this.pointers.values()];
      const other = a === last ? b : a;
      const before = Math.hypot(last.x - other.x, last.y - other.y);
      const after = Math.hypot(e.clientX - other.x, e.clientY - other.y);
      if (before > 0) {
        this.zoomAt(after / before, (e.clientX + other.x) / 2, (e.clientY + other.y) / 2);
      }
    }
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  }

  onUp(e) {
    this.pointers.delete(e.pointerId);
    if (this.pointers.size === 0) this.root.classList.remove("dragging");
  }
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}
