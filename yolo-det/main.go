// 📟 Makers - YOLO Object Detection
// YOLO Object Detection - Go Fyne (ONNX)
//
// Single-file Fyne app: YOLOv11 (ONNX) object detection with
// Image / Video / Webcam / Folder modes.
//
// Requires: Go 1.21+, fyne.io/fyne/v2 >= 2.6 (fyne.Do), cgo (gcc / NDK),
//
//	github.com/yalue/onnxruntime_go, golang.org/x/image
//
// Optional: to bundle the model inside the binary / APK, add `_ "embed"` to the
// imports and put   //go:embed yolo11n.onnx   directly above `embeddedModel`.
package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"fyne.io/fyne/v2"
	"fyne.io/fyne/v2/app"
	"fyne.io/fyne/v2/canvas"
	"fyne.io/fyne/v2/container"
	"fyne.io/fyne/v2/dialog"
	"fyne.io/fyne/v2/layout"
	"fyne.io/fyne/v2/storage"
	"fyne.io/fyne/v2/theme"
	"fyne.io/fyne/v2/widget"
	ort "github.com/yalue/onnxruntime_go"
	_ "golang.org/x/image/bmp"
	"golang.org/x/image/font"
	"golang.org/x/image/font/gofont/gobold"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
	_ "golang.org/x/image/webp"
)

const (
	appTitle        = "YOLO Object Detection - Go Fyne (ONNX)"
	brandTitle      = "📟 Makers - YOLO Object Detection"
	defaultConf     = 0.3
	nmsIoU          = 0.45
	startFullScreen = true // desktop fallback when Fyne has no Maximize(); F11 / Esc toggles
)

// Optional embedded model (see header comment).
var embeddedModel []byte

var cocoNames = []string{
	"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
	"fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
	"elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
	"skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
	"tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
	"sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
	"potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
	"microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
	"hair drier", "toothbrush",
}

func isMobile() bool { return fyne.CurrentDevice().IsMobile() }

func streamingSupported() bool {
	return runtime.GOOS == "windows" || runtime.GOOS == "linux" || runtime.GOOS == "darwin"
}

// ───────────────────────────── Theme ─────────────────────────────

type makersTheme struct{}

func (makersTheme) Color(n fyne.ThemeColorName, _ fyne.ThemeVariant) color.Color {
	switch n {
	case theme.ColorNameBackground:
		return color.NRGBA{14, 17, 32, 255}
	case theme.ColorNameButton:
		return color.NRGBA{38, 44, 74, 255}
	case theme.ColorNameForeground:
		return color.NRGBA{236, 239, 250, 255}
	case theme.ColorNameInputBackground:
		return color.NRGBA{24, 28, 50, 255}
	case theme.ColorNamePrimary:
		return color.NRGBA{124, 92, 255, 255}
	case theme.ColorNameFocus:
		return color.NRGBA{124, 92, 255, 120}
	case theme.ColorNameSelection:
		return color.NRGBA{124, 92, 255, 90}
	case theme.ColorNameHover:
		return color.NRGBA{255, 255, 255, 18}
	case theme.ColorNameSeparator:
		return color.NRGBA{44, 50, 82, 255}
	case theme.ColorNameHeaderBackground:
		return color.NRGBA{22, 26, 48, 255}
	case theme.ColorNameMenuBackground, theme.ColorNameOverlayBackground:
		return color.NRGBA{20, 24, 44, 255}
	case theme.ColorNameSuccess:
		return color.NRGBA{34, 197, 94, 255}
	case theme.ColorNameWarning:
		return color.NRGBA{245, 158, 11, 255}
	case theme.ColorNameError:
		return color.NRGBA{244, 63, 94, 255}
	}
	return theme.DefaultTheme().Color(n, theme.VariantDark)
}
func (makersTheme) Font(s fyne.TextStyle) fyne.Resource     { return theme.DefaultTheme().Font(s) }
func (makersTheme) Icon(n fyne.ThemeIconName) fyne.Resource { return theme.DefaultTheme().Icon(n) }
func (makersTheme) Size(n fyne.ThemeSizeName) float32       { return theme.DefaultTheme().Size(n) }

// ───────────────────────────── Detector (ONNX Runtime) ─────────────────────────────

type Detection struct {
	X1, Y1, X2, Y2, Score float32
	Class                 int
}

type Detector struct {
	mu         sync.Mutex
	session    *ort.AdvancedSession
	input      *ort.Tensor[float32]
	output     *ort.Tensor[float32]
	inW, inH   int
	nc, n      int
	transposed bool
	Names      []string
	Label      string
}

func initORT() error {
	if p := os.Getenv("ONNXRUNTIME_LIB"); p != "" {
		ort.SetSharedLibraryPath(p)
	} else {
		ort.SetSharedLibraryPath(findORTLib())
	}
	return ort.InitializeEnvironment()
}

func findORTLib() string {
	name := "libonnxruntime.so"
	switch runtime.GOOS {
	case "windows":
		name = "onnxruntime.dll"
	case "darwin":
		name = "libonnxruntime.dylib"
	case "android":
		return name // resolved by the Android loader from the APK's lib/<abi>/ folder
	}
	var dirs []string
	if exe, err := os.Executable(); err == nil {
		dirs = append(dirs, filepath.Dir(exe), filepath.Join(filepath.Dir(exe), "lib"))
	}
	if wd, err := os.Getwd(); err == nil {
		dirs = append(dirs, wd, filepath.Join(wd, "lib"))
	}
	for _, d := range dirs {
		p := filepath.Join(d, name)
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return name
}

func NewDetector(model []byte, label string) (*Detector, error) {
	if !ort.IsInitialized() {
		return nil, errors.New("ONNX Runtime is not initialised - put onnxruntime.dll / libonnxruntime.so next to the app or set ONNXRUNTIME_LIB")
	}
	ins, outs, err := ort.GetInputOutputInfoWithONNXData(model)
	if err != nil {
		return nil, fmt.Errorf("cannot read model: %w", err)
	}
	if len(ins) == 0 || len(outs) == 0 {
		return nil, errors.New("model has no inputs/outputs")
	}
	in, out := ins[0], outs[0]
	d := &Detector{inW: 640, inH: 640, Label: label}
	if len(in.Dimensions) == 4 {
		if v := in.Dimensions[2]; v > 0 {
			d.inH = int(v)
		}
		if v := in.Dimensions[3]; v > 0 {
			d.inW = int(v)
		}
	}
	if len(out.Dimensions) != 3 {
		return nil, fmt.Errorf("unsupported output shape %v (expected [1, 4+classes, N])", out.Dimensions)
	}
	C := 84
	N := (d.inH/8)*(d.inW/8) + (d.inH/16)*(d.inW/16) + (d.inH/32)*(d.inW/32)
	oshape := ort.NewShape(1, int64(C), int64(N))
	if a, b := int(out.Dimensions[1]), int(out.Dimensions[2]); a > 0 && b > 0 {
		if a < b {
			C, N = a, b
		} else {
			C, N = b, a
			d.transposed = true
		}
		oshape = ort.NewShape(1, int64(a), int64(b))
	}
	if C < 5 {
		return nil, fmt.Errorf("unsupported output shape %v", out.Dimensions)
	}
	d.nc, d.n = C-4, N
	if d.nc == len(cocoNames) {
		d.Names = cocoNames
	} else {
		for i := 0; i < d.nc; i++ {
			d.Names = append(d.Names, fmt.Sprintf("class %d", i))
		}
	}
	if d.input, err = ort.NewEmptyTensor[float32](ort.NewShape(1, 3, int64(d.inH), int64(d.inW))); err != nil {
		return nil, err
	}
	if d.output, err = ort.NewEmptyTensor[float32](oshape); err != nil {
		d.input.Destroy()
		return nil, err
	}
	opts, oerr := ort.NewSessionOptions()
	if oerr != nil {
		opts = nil
	} else {
		defer opts.Destroy()
		_ = opts.SetIntraOpNumThreads(max(1, min(runtime.NumCPU(), 8)))
	}
	d.session, err = ort.NewAdvancedSessionWithONNXData(model, []string{in.Name}, []string{out.Name},
		[]ort.Value{d.input}, []ort.Value{d.output}, opts)
	if err != nil {
		d.input.Destroy()
		d.output.Destroy()
		return nil, fmt.Errorf("cannot create session: %w", err)
	}
	return d, nil
}

func (d *Detector) Close() {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.session != nil {
		d.session.Destroy()
		d.session = nil
	}
	if d.input != nil {
		d.input.Destroy()
		d.input = nil
	}
	if d.output != nil {
		d.output.Destroy()
		d.output = nil
	}
}

func toRGBA(img image.Image) *image.RGBA {
	if r, ok := img.(*image.RGBA); ok && r.Rect.Min == (image.Point{}) {
		return r
	}
	b := img.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(dst, dst.Bounds(), img, b.Min, draw.Src)
	return dst
}

func (d *Detector) Detect(img image.Image, conf float32) ([]Detection, error) {
	src := toRGBA(img)
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.session == nil {
		return nil, errors.New("model is not loaded")
	}
	scale, padX, padY := d.preprocess(src)
	if err := d.session.Run(); err != nil {
		return nil, err
	}
	return d.postprocess(conf, scale, padX, padY, src.Rect.Dx(), src.Rect.Dy()), nil
}

// letterbox + bilinear resize + RGB/255 + CHW, written straight into the input tensor.
func (d *Detector) preprocess(src *image.RGBA) (scale float32, padX, padY int) {
	sw, sh := src.Rect.Dx(), src.Rect.Dy()
	scale = min(float32(d.inW)/float32(sw), float32(d.inH)/float32(sh))
	nw := min(d.inW, max(1, int(math.Round(float64(sw)*float64(scale)))))
	nh := min(d.inH, max(1, int(math.Round(float64(sh)*float64(scale)))))
	padX, padY = (d.inW-nw)/2, (d.inH-nh)/2
	data := d.input.GetData()
	for i := range data {
		data[i] = 114.0 / 255.0
	}
	plane := d.inW * d.inH
	inv := 1 / scale
	xs0, xs1 := make([]int, nw), make([]int, nw)
	xw := make([]float32, nw)
	for x := 0; x < nw; x++ {
		fx := max(0, (float32(x)+0.5)*inv-0.5)
		fx = min(fx, float32(sw-1))
		x0 := int(fx)
		xs0[x], xs1[x], xw[x] = x0*4, min(x0+1, sw-1)*4, fx-float32(x0)
	}
	p := src.Pix
	for y := 0; y < nh; y++ {
		fy := max(0, (float32(y)+0.5)*inv-0.5)
		fy = min(fy, float32(sh-1))
		y0 := int(fy)
		wy := fy - float32(y0)
		r0, r1 := y0*src.Stride, min(y0+1, sh-1)*src.Stride
		o := (y+padY)*d.inW + padX
		for x := 0; x < nw; x++ {
			wx := xw[x]
			a, b, c, e := r0+xs0[x], r0+xs1[x], r1+xs0[x], r1+xs1[x]
			for ch := 0; ch < 3; ch++ {
				top := float32(p[a+ch])*(1-wx) + float32(p[b+ch])*wx
				bot := float32(p[c+ch])*(1-wx) + float32(p[e+ch])*wx
				data[ch*plane+o+x] = (top*(1-wy) + bot*wy) / 255
			}
		}
	}
	return
}

func (d *Detector) postprocess(conf, scale float32, padX, padY, sw, sh int) []Detection {
	out := d.output.GetData()
	C, N := d.nc+4, d.n
	at := func(c, i int) float32 {
		if d.transposed {
			return out[i*C+c]
		}
		return out[c*N+i]
	}
	clamp := func(v, lo, hi float32) float32 { return min(max(v, lo), hi) }
	var cand []Detection
	for i := 0; i < N; i++ {
		best, bs := -1, float32(0)
		for c := 0; c < d.nc; c++ {
			if s := at(4+c, i); s > bs {
				bs, best = s, c
			}
		}
		if best < 0 || bs < conf {
			continue
		}
		cx, cy, w, h := at(0, i), at(1, i), at(2, i), at(3, i)
		x1 := clamp((cx-w/2-float32(padX))/scale, 0, float32(sw))
		y1 := clamp((cy-h/2-float32(padY))/scale, 0, float32(sh))
		x2 := clamp((cx+w/2-float32(padX))/scale, 0, float32(sw))
		y2 := clamp((cy+h/2-float32(padY))/scale, 0, float32(sh))
		if x2-x1 < 1 || y2-y1 < 1 {
			continue
		}
		cand = append(cand, Detection{X1: x1, Y1: y1, X2: x2, Y2: y2, Score: bs, Class: best})
	}
	return nms(cand, nmsIoU)
}

func iou(a, b Detection) float32 {
	iw := min(a.X2, b.X2) - max(a.X1, b.X1)
	ih := min(a.Y2, b.Y2) - max(a.Y1, b.Y1)
	if iw <= 0 || ih <= 0 {
		return 0
	}
	inter := iw * ih
	u := (a.X2-a.X1)*(a.Y2-a.Y1) + (b.X2-b.X1)*(b.Y2-b.Y1) - inter
	if u <= 0 {
		return 0
	}
	return inter / u
}

func nms(dets []Detection, thr float32) []Detection {
	sort.Slice(dets, func(a, b int) bool { return dets[a].Score > dets[b].Score })
	var keep []Detection
	for _, d := range dets {
		ok := true
		for _, k := range keep {
			if k.Class == d.Class && iou(k, d) > thr {
				ok = false
				break
			}
		}
		if ok {
			keep = append(keep, d)
			if len(keep) >= 300 {
				break
			}
		}
	}
	return keep
}

// ───────────────────────────── Drawing ─────────────────────────────

func hsv(h, s, v float64) color.NRGBA {
	i := int(h * 6)
	f := h*6 - float64(i)
	p, q, t := v*(1-s), v*(1-f*s), v*(1-(1-f)*s)
	var r, g, b float64
	switch i % 6 {
	case 0:
		r, g, b = v, t, p
	case 1:
		r, g, b = q, v, p
	case 2:
		r, g, b = p, v, t
	case 3:
		r, g, b = p, q, v
	case 4:
		r, g, b = t, p, v
	default:
		r, g, b = v, p, q
	}
	return color.NRGBA{uint8(r * 255), uint8(g * 255), uint8(b * 255), 255}
}

func classColor(id int) color.NRGBA { return hsv(math.Mod(float64(id)*0.61803398875, 1), 0.72, 0.98) }

func className(names []string, id int) string {
	if id >= 0 && id < len(names) {
		return names[id]
	}
	return fmt.Sprintf("class %d", id)
}

var (
	fontOnce   sync.Once
	fontParsed *opentype.Font
	faceCache  = map[int]font.Face{}
	annotateMu sync.Mutex
)

func getFace(px float64) font.Face {
	fontOnce.Do(func() { fontParsed, _ = opentype.Parse(gobold.TTF) })
	if fontParsed == nil {
		return nil
	}
	key := int(math.Round(px))
	if f, ok := faceCache[key]; ok {
		return f
	}
	f, err := opentype.NewFace(fontParsed, &opentype.FaceOptions{Size: float64(key), DPI: 72, Hinting: font.HintingFull})
	if err != nil {
		return nil
	}
	faceCache[key] = f
	return f
}

func fillRect(dst *image.RGBA, r image.Rectangle, c color.Color) {
	r = r.Intersect(dst.Bounds())
	if r.Empty() {
		return
	}
	draw.Draw(dst, r, image.NewUniform(c), image.Point{}, draw.Src)
}

// annotate draws boxes + "class score%" labels on a full-resolution copy.
func annotate(src image.Image, dets []Detection, names []string) *image.RGBA {
	b := src.Bounds()
	out := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(out, out.Bounds(), src, b.Min, draw.Src)
	if len(dets) == 0 {
		return out
	}
	annotateMu.Lock()
	defer annotateMu.Unlock()
	W, H := out.Rect.Dx(), out.Rect.Dy()
	long := max(W, H)
	thick := max(2, long/360)
	face := getFace(math.Max(13, float64(long)/52))
	asc, desc := 0, 0
	if face != nil {
		m := face.Metrics()
		asc, desc = m.Ascent.Ceil(), m.Descent.Ceil()
	}
	pad := max(3, thick*2)
	for _, d := range dets {
		col := classColor(d.Class)
		x1, y1, x2, y2 := int(d.X1), int(d.Y1), int(d.X2), int(d.Y2)
		fillRect(out, image.Rect(x1, y1, x2, y1+thick), col)
		fillRect(out, image.Rect(x1, y2-thick, x2, y2), col)
		fillRect(out, image.Rect(x1, y1, x1+thick, y2), col)
		fillRect(out, image.Rect(x2-thick, y1, x2, y2), col)
		if face == nil {
			continue
		}
		label := fmt.Sprintf("%s %.0f%%", className(names, d.Class), d.Score*100)
		lw := font.MeasureString(face, label).Ceil() + pad*2
		lh := asc + desc + pad*2
		lx, ly := x1, y1-lh
		if ly < 0 {
			ly = y1
		}
		if lx+lw > W {
			lx = max(0, W-lw)
		}
		fillRect(out, image.Rect(lx, ly, lx+lw, ly+lh), col)
		tc := color.NRGBA{255, 255, 255, 255}
		if 0.299*float64(col.R)+0.587*float64(col.G)+0.114*float64(col.B) > 140 {
			tc = color.NRGBA{10, 10, 20, 255}
		}
		dr := &font.Drawer{Dst: out, Src: image.NewUniform(tc), Face: face, Dot: fixed.P(lx+pad, ly+pad+asc)}
		dr.DrawString(label)
	}
	return out
}

// ───────────────────────────── UI widgets ─────────────────────────────

// Viewer: dark rounded canvas with the image, a hint text and an optional FPS badge.
type Viewer struct {
	Box      fyne.CanvasObject
	img      *canvas.Image
	hint     *widget.Label
	fps      *canvas.Text
	hintText string
}

var blank = image.NewRGBA(image.Rect(0, 0, 1, 1))

func NewViewer(hint string, withFPS bool) *Viewer {
	bg := canvas.NewRectangle(color.NRGBA{10, 12, 24, 255})
	bg.CornerRadius = 10
	bg.StrokeColor = color.NRGBA{70, 76, 130, 255}
	bg.StrokeWidth = 1.5
	bg.SetMinSize(fyne.NewSize(260, 190))
	v := &Viewer{hintText: hint}
	v.img = canvas.NewImageFromImage(blank)
	v.img.FillMode = canvas.ImageFillContain
	v.img.ScaleMode = canvas.ImageScaleSmooth
	v.hint = widget.NewLabelWithStyle(hint, fyne.TextAlignCenter, fyne.TextStyle{Italic: true})
	v.hint.Wrapping = fyne.TextWrapWord
	layers := []fyne.CanvasObject{bg, container.NewCenter(v.hint), container.NewPadded(v.img)}
	if withFPS {
		bb := canvas.NewRectangle(color.NRGBA{0, 0, 0, 180})
		bb.CornerRadius = 8
		bb.SetMinSize(fyne.NewSize(200, 32))
		v.fps = canvas.NewText("FPS --", color.NRGBA{74, 222, 128, 255})
		v.fps.TextStyle = fyne.TextStyle{Bold: true}
		v.fps.TextSize = 16
		badge := container.NewStack(bb, container.NewCenter(v.fps))
		layers = append(layers, container.NewBorder(container.NewHBox(container.NewPadded(badge), layout.NewSpacer()), nil, nil, nil))
	}
	v.Box = container.NewStack(layers...)
	return v
}

func (v *Viewer) Show(img image.Image) {
	fyne.Do(func() {
		v.img.Image = img
		v.hint.Hide()
		v.img.Refresh()
	})
}

func (v *Viewer) Clear() {
	fyne.Do(func() {
		v.img.Image = blank
		v.hint.Show()
		v.img.Refresh()
		if v.fps != nil {
			v.fps.Text = "FPS --"
			v.fps.Refresh()
		}
	})
}

func (v *Viewer) SetFPS(fps, ms float64) {
	if v.fps == nil {
		return
	}
	fyne.Do(func() {
		v.fps.Text = fmt.Sprintf("FPS %.1f  |  %.0f ms", fps, ms)
		v.fps.Refresh()
	})
}

// Analysis: compact results table (class colour swatch, count, mean confidence).
type Analysis struct {
	Box     fyne.CanvasObject
	summary *widget.Label
	list    *fyne.Container
}

func NewAnalysis() *Analysis {
	a := &Analysis{}
	a.summary = widget.NewLabel("No detections yet")
	a.summary.Wrapping = fyne.TextWrapWord
	a.list = container.NewVBox()
	minW := canvas.NewRectangle(color.Transparent)
	minW.SetMinSize(fyne.NewSize(280, 10))
	content := container.NewBorder(a.summary, nil, nil, nil, container.NewVScroll(a.list))
	a.Box = widget.NewCard("Results Analysis", "Classes, counts, mean confidence", container.NewStack(minW, content))
	return a
}

func (a *Analysis) Reset() {
	fyne.Do(func() {
		a.summary.SetText("No detections yet")
		a.list.RemoveAll()
	})
}

func (a *Analysis) Update(dets []Detection, names []string, ms float64) {
	type agg struct {
		n   int
		sum float32
	}
	m := map[int]*agg{}
	var total float32
	for _, d := range dets {
		g := m[d.Class]
		if g == nil {
			g = &agg{}
			m[d.Class] = g
		}
		g.n++
		g.sum += d.Score
		total += d.Score
	}
	ids := make([]int, 0, len(m))
	for id := range m {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		if m[ids[i]].n != m[ids[j]].n {
			return m[ids[i]].n > m[ids[j]].n
		}
		return ids[i] < ids[j]
	})
	avg := float32(0)
	if len(dets) > 0 {
		avg = total / float32(len(dets))
	}
	fyne.Do(func() {
		a.summary.SetText(fmt.Sprintf("Objects: %d   Classes: %d   Avg conf: %.2f   Time: %.0f ms", len(dets), len(ids), avg, ms))
		a.list.RemoveAll()
		if len(ids) == 0 {
			a.list.Refresh()
			return
		}
		sp := canvas.NewRectangle(color.Transparent)
		sp.SetMinSize(fyne.NewSize(14, 1))
		bold := fyne.TextStyle{Bold: true}
		a.list.Add(container.NewBorder(nil, nil, sp, nil, container.NewGridWithColumns(3,
			widget.NewLabelWithStyle("Class", fyne.TextAlignLeading, bold),
			widget.NewLabelWithStyle("Count", fyne.TextAlignCenter, bold),
			widget.NewLabelWithStyle("Avg conf", fyne.TextAlignCenter, bold))))
		for _, id := range ids {
			g := m[id]
			sw := canvas.NewRectangle(classColor(id))
			sw.CornerRadius = 4
			sw.SetMinSize(fyne.NewSize(14, 14))
			name := widget.NewLabel(className(names, id))
			name.Truncation = fyne.TextTruncateEllipsis
			a.list.Add(container.NewBorder(nil, nil, container.NewCenter(sw), nil, container.NewGridWithColumns(3,
				name,
				widget.NewLabelWithStyle(fmt.Sprint(g.n), fyne.TextAlignCenter, bold),
				widget.NewLabelWithStyle(fmt.Sprintf("%.2f", g.sum/float32(g.n)), fyne.TextAlignCenter, fyne.TextStyle{}))))
		}
		a.list.Refresh()
	})
}

// ───────────────────────────── ffmpeg streaming (video + webcam) ─────────────────────────────

var ffmpegPath struct {
	once sync.Once
	path string
}

func findFFmpeg() string {
	ffmpegPath.once.Do(func() {
		if p := os.Getenv("FFMPEG_PATH"); p != "" {
			ffmpegPath.path = p
			return
		}
		name := "ffmpeg"
		if runtime.GOOS == "windows" {
			name = "ffmpeg.exe"
		}
		if exe, err := os.Executable(); err == nil {
			p := filepath.Join(filepath.Dir(exe), name)
			if _, err := os.Stat(p); err == nil {
				ffmpegPath.path = p
				return
			}
		}
		if p, err := exec.LookPath("ffmpeg"); err == nil {
			ffmpegPath.path = p
		}
	})
	return ffmpegPath.path
}

// hideConsole stops a console window flashing on Windows (reflection keeps this file buildable everywhere).
func hideConsole(cmd *exec.Cmd) {
	if runtime.GOOS != "windows" {
		return
	}
	attr := &syscall.SysProcAttr{}
	v := reflect.ValueOf(attr).Elem()
	if f := v.FieldByName("HideWindow"); f.IsValid() && f.CanSet() {
		f.SetBool(true)
	}
	if f := v.FieldByName("CreationFlags"); f.IsValid() && f.CanSet() {
		f.SetUint(0x08000000) // CREATE_NO_WINDOW
	}
	cmd.SysProcAttr = attr
}

type Stream struct {
	cancel  context.CancelFunc
	done    chan struct{}
	paused  atomic.Bool
	stopped atomic.Bool
}

func (s *Stream) Stop() {
	s.stopped.Store(true)
	s.cancel()
	select {
	case <-s.done:
	case <-time.After(2 * time.Second):
	}
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return strings.TrimSpace(lines[len(lines)-1])
}

// readJPEGFrame returns the bytes of one JPEG (SOI FFD8 ... EOI FFD9) from the MJPEG pipe.
// (image/jpeg.Decode reads ahead and discards bytes, so it cannot be chained on a stream.)
func readJPEGFrame(br *bufio.Reader, buf *bytes.Buffer) ([]byte, error) {
	buf.Reset()
	var prev byte
	started := false
	for {
		b, err := br.ReadByte()
		if err != nil {
			return nil, err
		}
		if !started {
			if prev == 0xFF && b == 0xD8 {
				started = true
				buf.WriteByte(0xFF)
				buf.WriteByte(0xD8)
			}
			prev = b
			continue
		}
		buf.WriteByte(b)
		if prev == 0xFF && b == 0xD9 {
			return buf.Bytes(), nil
		}
		prev = b
	}
}

// startStream runs ffmpeg and decodes the MJPEG pipe. dropOld=true keeps only the newest frame (webcam).
func startStream(args []string, dropOld bool, onFrame func(image.Image), onEnd func(error)) (*Stream, error) {
	ff := findFFmpeg()
	if ff == "" {
		return nil, errors.New("ffmpeg not found. Install it (or put ffmpeg next to the app / set FFMPEG_PATH) - needed for video and webcam modes")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cmd := exec.CommandContext(ctx, ff, args...)
	hideConsole(cmd)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, err
	}
	s := &Stream{cancel: cancel, done: make(chan struct{})}
	frames := make(chan image.Image, 1)
	go func() {
		defer close(frames)
		br := bufio.NewReaderSize(out, 1<<20)
		var buf bytes.Buffer
		bad := 0
		for {
			data, err := readJPEGFrame(br, &buf)
			if err != nil {
				return
			}
			img, err := jpeg.Decode(bytes.NewReader(data))
			if err != nil {
				if bad++; bad > 30 {
					return
				}
				continue
			}
			bad = 0
			if dropOld {
				select {
				case frames <- img:
				default:
					select {
					case <-frames:
					default:
					}
					select {
					case frames <- img:
					default:
					}
				}
			} else {
				select {
				case frames <- img:
				case <-ctx.Done():
					return
				}
			}
		}
	}()
	go func() {
		for img := range frames {
			for s.paused.Load() && ctx.Err() == nil {
				time.Sleep(25 * time.Millisecond)
			}
			if ctx.Err() != nil {
				break
			}
			onFrame(img)
		}
		cancel()
		for range frames {
		}
		_ = cmd.Wait()
		if !s.stopped.Load() {
			if msg := strings.TrimSpace(stderr.String()); msg != "" {
				onEnd(errors.New(lastLine(msg)))
			} else {
				onEnd(nil)
			}
		}
		close(s.done)
	}()
	return s, nil
}

func videoArgs(path string) []string {
	return []string{"-hide_banner", "-loglevel", "error", "-re", "-i", path,
		"-vf", "scale='min(1280,iw)':-2", "-pix_fmt", "yuvj420p", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "2", "-"}
}

type Camera struct {
	Name string
	Dev  string
	Num  int
}

func camArgs(c Camera) []string {
	args := []string{"-hide_banner", "-loglevel", "error", "-fflags", "nobuffer"}
	if runtime.GOOS == "windows" {
		args = append(args, "-f", "dshow", "-rtbufsize", "64M")
		if c.Num > 0 {
			args = append(args, "-video_device_number", fmt.Sprint(c.Num))
		}
		args = append(args, "-i", c.Dev)
	} else {
		args = append(args, "-f", "v4l2", "-i", c.Dev)
	}
	return append(args, "-pix_fmt", "yuvj420p", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "-")
}

var (
	reDShowVideo = regexp.MustCompile(`"([^"]+)"\s+\(video\)`)
	reQuoted     = regexp.MustCompile(`"([^"]+)"`)
)

func scanCameras() []Camera {
	switch runtime.GOOS {
	case "windows":
		return scanDShow()
	case "linux":
		return scanV4L2()
	}
	return nil
}

func scanDShow() []Camera {
	ff := findFFmpeg()
	if ff == "" {
		return nil
	}
	cmd := exec.Command(ff, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy")
	hideConsole(cmd)
	out, _ := cmd.CombinedOutput() // ffmpeg exits non-zero here by design
	lines := strings.Split(string(out), "\n")
	var names []string
	for _, l := range lines {
		if m := reDShowVideo.FindStringSubmatch(l); m != nil {
			names = append(names, m[1])
		}
	}
	if len(names) == 0 { // older ffmpeg: section based output
		inVideo := false
		for _, l := range lines {
			low := strings.ToLower(l)
			switch {
			case strings.Contains(low, "directshow video devices"):
				inVideo = true
			case strings.Contains(low, "directshow audio devices"):
				inVideo = false
			case inVideo && !strings.Contains(low, "alternative name"):
				if m := reQuoted.FindStringSubmatch(l); m != nil {
					names = append(names, m[1])
				}
			}
		}
	}
	seen := map[string]int{}
	var cams []Camera
	for _, n := range names {
		num := seen[n]
		seen[n]++
		disp := n
		if num > 0 {
			disp = fmt.Sprintf("%s #%d", n, num+1)
		}
		cams = append(cams, Camera{Name: disp, Dev: "video=" + n, Num: num})
	}
	return cams
}

func scanV4L2() []Camera {
	paths, _ := filepath.Glob("/dev/video*")
	sort.Strings(paths)
	var cams []Camera
	for _, p := range paths {
		base := filepath.Base(p)
		if idx, err := os.ReadFile("/sys/class/video4linux/" + base + "/index"); err == nil {
			if s := strings.TrimSpace(string(idx)); s != "" && s != "0" {
				continue // metadata node
			}
		}
		name := base
		if nb, err := os.ReadFile("/sys/class/video4linux/" + base + "/name"); err == nil && strings.TrimSpace(string(nb)) != "" {
			name = strings.TrimSpace(string(nb))
		}
		cams = append(cams, Camera{Name: fmt.Sprintf("%s (%s)", name, base), Dev: p})
	}
	return cams
}

// streamUI glues a Stream to a Viewer + Analysis (shared by video and webcam tabs).
type streamUI struct {
	app    *App
	viewer *Viewer
	ana    *Analysis
	stream *Stream
	gen    int
	last   *image.RGBA
}

func (u *streamUI) running() bool { return u.stream != nil }

func (u *streamUI) togglePause() bool {
	p := !u.stream.paused.Load()
	u.stream.paused.Store(p)
	return p
}

func (u *streamUI) stop() {
	if u.stream != nil {
		u.stream.Stop()
		u.stream = nil
	}
	u.gen++
}

func (u *streamUI) start(args []string, dropOld bool, onEnd func(error)) error {
	u.stop()
	g := u.gen
	var lastT, lastAna time.Time
	var fps float64
	s, err := startStream(args, dropOld, func(img image.Image) {
		dets, ms, err := u.app.detect(img)
		if err != nil {
			fyne.Do(func() {
				if g == u.gen {
					u.stop()
					onEnd(err)
				}
			})
			return
		}
		res := annotate(img, dets, u.app.names())
		now := time.Now()
		if !lastT.IsZero() {
			inst := 1 / now.Sub(lastT).Seconds()
			if fps == 0 {
				fps = inst
			} else {
				fps = fps*0.85 + inst*0.15
			}
		}
		lastT = now
		f := fps
		upd := now.Sub(lastAna) > 300*time.Millisecond
		if upd {
			lastAna = now
		}
		fyne.Do(func() {
			if g != u.gen {
				return
			}
			u.last = res
			u.viewer.Show(res)
			u.viewer.SetFPS(f, ms)
			if upd {
				u.ana.Update(dets, u.app.names(), ms)
			}
		})
	}, func(err error) {
		fyne.Do(func() {
			if g == u.gen {
				u.stream = nil
				onEnd(err)
			}
		})
	})
	if err != nil {
		return err
	}
	u.stream = s
	return nil
}

// ───────────────────────────── App ─────────────────────────────

type App struct {
	fa       fyne.App
	win      fyne.Window
	mu       sync.RWMutex
	det      *Detector
	confV    float32
	status   *widget.Label
	modelLbl *widget.Label
	onConf   []func()
	onStart  []func()
	stopAll  func()
	ortErr   error
}

func (a *App) conf() float32 { a.mu.RLock(); defer a.mu.RUnlock(); return a.confV }

func (a *App) detector() *Detector { a.mu.RLock(); defer a.mu.RUnlock(); return a.det }

func (a *App) names() []string {
	if d := a.detector(); d != nil {
		return d.Names
	}
	return cocoNames
}

func (a *App) setStatus(s string) { fyne.Do(func() { a.status.SetText(s) }) }

func (a *App) detect(img image.Image) ([]Detection, float64, error) {
	d := a.detector()
	if d == nil {
		return nil, 0, errors.New("no model loaded - press \"Load Model\" and pick a YOLO11 .onnx file")
	}
	t := time.Now()
	dets, err := d.Detect(img, a.conf())
	return dets, float64(time.Since(t).Microseconds()) / 1000, err
}

func (a *App) setModel(data []byte, label string) error {
	d, err := NewDetector(data, label)
	if err != nil {
		return err
	}
	a.mu.Lock()
	old := a.det
	a.det = d
	a.mu.Unlock()
	if old != nil {
		old.Close()
	}
	fyne.Do(func() {
		a.modelLbl.SetText(fmt.Sprintf("Model: %s  |  %dx%d  |  %d classes", label, d.inW, d.inH, d.nc))
	})
	a.setStatus("Model loaded - ready")
	return nil
}

func (a *App) autoLoadModel() {
	if len(embeddedModel) > 0 {
		if err := a.setModel(embeddedModel, "embedded"); err != nil {
			a.setStatus("Model error: " + err.Error())
		}
		return
	}
	var cands []string
	if p := os.Getenv("YOLO_MODEL"); p != "" {
		cands = append(cands, p)
	}
	var dirs []string
	if exe, err := os.Executable(); err == nil {
		dirs = append(dirs, filepath.Dir(exe))
	}
	if wd, err := os.Getwd(); err == nil {
		dirs = append(dirs, wd)
	}
	for _, d := range dirs {
		cands = append(cands, filepath.Join(d, "yolo11n.onnx"), filepath.Join(d, "models", "yolo11n.onnx"))
		if m, _ := filepath.Glob(filepath.Join(d, "*.onnx")); len(m) > 0 {
			cands = append(cands, m[0])
		}
	}
	for _, p := range cands {
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		if err := a.setModel(data, filepath.Base(p)); err != nil {
			a.setStatus("Model error: " + err.Error())
		}
		return
	}
	a.setStatus("No model found - press \"Load Model\" and choose YOLO11 .onnx file")
}

func (a *App) pickModel() {
	a.openFile([]string{".onnx"}, func(r fyne.URIReadCloser) {
		defer r.Close()
		data, err := io.ReadAll(r)
		if err != nil {
			dialog.ShowError(err, a.win)
			return
		}
		name := r.URI().Name()
		a.setStatus("Loading model…")
		go func() {
			if err := a.setModel(data, name); err != nil {
				fyne.Do(func() { dialog.ShowError(err, a.win); a.status.SetText("Model error") })
			}
		}()
	})
}

func (a *App) openFile(exts []string, cb func(fyne.URIReadCloser)) {
	fd := dialog.NewFileOpen(func(r fyne.URIReadCloser, err error) {
		if err != nil {
			dialog.ShowError(err, a.win)
			return
		}
		if r == nil {
			return
		}
		cb(r)
	}, a.win)
	if len(exts) > 0 {
		fd.SetFilter(storage.NewExtensionFileFilter(exts))
	}
	if !isMobile() {
		fd.Resize(fyne.NewSize(900, 620))
	}
	fd.Show()
}

func (a *App) saveRGBA(img *image.RGBA, name string) {
	if img == nil {
		dialog.ShowInformation("Nothing to save", "Run a detection first.", a.win)
		return
	}
	fd := dialog.NewFileSave(func(w fyne.URIWriteCloser, err error) {
		if err != nil {
			dialog.ShowError(err, a.win)
			return
		}
		if w == nil {
			return
		}
		defer w.Close()
		var e error
		switch strings.ToLower(filepath.Ext(w.URI().Name())) {
		case ".jpg", ".jpeg":
			e = jpeg.Encode(w, img, &jpeg.Options{Quality: 95})
		default:
			e = png.Encode(w, img)
		}
		if e != nil {
			dialog.ShowError(e, a.win)
			return
		}
		a.setStatus("Saved: " + w.URI().Name())
	}, a.win)
	fd.SetFileName(name)
	fd.SetFilter(storage.NewExtensionFileFilter([]string{".png", ".jpg", ".jpeg"}))
	if !isMobile() {
		fd.Resize(fyne.NewSize(900, 620))
	}
	fd.Show()
}

func btn(label string, icon fyne.Resource, imp widget.Importance, fn func()) *widget.Button {
	b := widget.NewButtonWithIcon(label, icon, fn)
	b.Importance = imp
	return b
}

func toolbar(items ...fyne.CanvasObject) fyne.CanvasObject {
	sz := fyne.NewSize(172, 42)
	if isMobile() {
		sz = fyne.NewSize(150, 46)
	}
	return container.NewGridWrap(sz, items...)
}

func (a *App) tabLayout(top fyne.CanvasObject, main fyne.CanvasObject, ana *Analysis) fyne.CanvasObject {
	var body fyne.CanvasObject
	if isMobile() {
		s := container.NewVSplit(main, ana.Box)
		s.SetOffset(0.66)
		body = s
	} else {
		s := container.NewHSplit(main, ana.Box)
		s.SetOffset(0.76)
		body = s
	}
	return container.NewBorder(container.NewPadded(top), nil, nil, nil, body)
}

func (a *App) unsupportedTab(mode string) fyne.CanvasObject {
	l := widget.NewLabel(mode + " mode relies on the ffmpeg helper process, which is only available on desktop (Windows / Linux).\nOn this device please use the Image and Folder modes.")
	l.Wrapping = fyne.TextWrapWord
	return container.NewCenter(widget.NewCard(mode+" inference", "Not available on this platform", l))
}

// ── Image tab ──

func (a *App) buildImageTab() fyne.CanvasObject {
	v := NewViewer("Select an image to run object detection", false)
	ana := NewAnalysis()
	info := widget.NewLabel("No image selected")
	var (
		src  image.Image
		res  *image.RGBA
		name string
		gen  int
	)
	orig := widget.NewCheck("Show original", nil)
	show := func() {
		if src == nil {
			return
		}
		if orig.Checked || res == nil {
			v.Show(src)
		} else {
			v.Show(res)
		}
	}
	run := func() {
		if src == nil {
			return
		}
		gen++
		g, s, nm := gen, src, name
		a.setStatus("Running inference…")
		go func() {
			dets, ms, err := a.detect(s)
			if err != nil {
				fyne.Do(func() { dialog.ShowError(err, a.win); a.status.SetText("Error") })
				return
			}
			r := annotate(s, dets, a.names())
			fyne.Do(func() {
				if g != gen {
					return
				}
				res = r
				show()
				ana.Update(dets, a.names(), ms)
				a.status.SetText(fmt.Sprintf("%s - %d objects in %.0f ms", nm, len(dets), ms))
			})
		}()
	}
	orig.OnChanged = func(bool) { show() }
	a.onConf = append(a.onConf, run)

	selectBtn := btn("Select Image", theme.FileImageIcon(), widget.HighImportance, func() {
		a.openFile([]string{".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}, func(r fyne.URIReadCloser) {
			defer r.Close()
			img, _, err := image.Decode(r)
			if err != nil {
				dialog.ShowError(err, a.win)
				return
			}
			src, res, name = img, nil, r.URI().Name()
			info.SetText(fmt.Sprintf("%s  |  %d x %d px", name, img.Bounds().Dx(), img.Bounds().Dy()))
			v.Show(img)
			ana.Reset()
			run()
		})
	})
	rerun := btn("Re-run", theme.ViewRefreshIcon(), widget.MediumImportance, run)
	saveBtn := btn("Save Result", theme.DocumentSaveIcon(), widget.SuccessImportance, func() {
		a.saveRGBA(res, strings.TrimSuffix(name, filepath.Ext(name))+"_result.png")
	})
	clearBtn := btn("Clear", theme.DeleteIcon(), widget.DangerImportance, func() {
		gen++
		src, res, name = nil, nil, ""
		v.Clear()
		ana.Reset()
		info.SetText("No image selected")
		a.setStatus("Cleared")
	})
	top := container.NewVBox(toolbar(selectBtn, rerun, saveBtn, clearBtn, orig), info)
	return a.tabLayout(top, v.Box, ana)
}

// ── Video tab ──

func (a *App) buildVideoTab() (fyne.CanvasObject, func()) {
	if !streamingSupported() {
		return a.unsupportedTab("Video"), func() {}
	}
	v := NewViewer("Select a video file to start", true)
	ana := NewAnalysis()
	u := &streamUI{app: a, viewer: v, ana: ana}
	info := widget.NewLabel("No video selected")
	var path string
	var playBtn *widget.Button
	setPlay := func(playing bool) {
		if playing {
			playBtn.SetText("Pause")
			playBtn.SetIcon(theme.MediaPauseIcon())
		} else {
			playBtn.SetText("Play")
			playBtn.SetIcon(theme.MediaPlayIcon())
		}
	}
	start := func() {
		if path == "" {
			dialog.ShowInformation("No video", "Select a video file first.", a.win)
			return
		}
		ana.Reset()
		err := u.start(videoArgs(path), false, func(err error) {
			setPlay(false)
			if err != nil {
				dialog.ShowError(err, a.win)
				a.status.SetText("Video error")
				return
			}
			a.status.SetText("Video finished")
		})
		if err != nil {
			dialog.ShowError(err, a.win)
			return
		}
		setPlay(true)
		a.setStatus("Playing…")
	}
	selectBtn := btn("Select Video", theme.MediaVideoIcon(), widget.HighImportance, func() {
		a.openFile([]string{".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".flv", ".m4v"}, func(r fyne.URIReadCloser) {
			path = r.URI().Path()
			info.SetText(r.URI().Name())
			r.Close()
			start()
		})
	})
	playBtn = btn("Play", theme.MediaPlayIcon(), widget.SuccessImportance, func() {
		if u.running() {
			p := u.togglePause()
			setPlay(!p)
			if p {
				a.setStatus("Paused")
			} else {
				a.setStatus("Playing…")
			}
			return
		}
		start()
	})
	stopBtn := btn("Stop", theme.MediaStopIcon(), widget.WarningImportance, func() {
		u.stop()
		setPlay(false)
		a.setStatus("Stopped")
	})
	saveBtn := btn("Save Frame", theme.DocumentSaveIcon(), widget.MediumImportance, func() {
		a.saveRGBA(u.last, "video_frame.png")
	})
	clearBtn := btn("Clear", theme.DeleteIcon(), widget.DangerImportance, func() {
		u.stop()
		u.last = nil
		path = ""
		setPlay(false)
		v.Clear()
		ana.Reset()
		info.SetText("No video selected")
		a.setStatus("Cleared")
	})
	top := container.NewVBox(toolbar(selectBtn, playBtn, stopBtn, saveBtn, clearBtn), info)
	return a.tabLayout(top, v.Box, ana), u.stop
}

// ── Webcam tab ──

func (a *App) buildWebcamTab() (fyne.CanvasObject, func()) {
	if !streamingSupported() {
		return a.unsupportedTab("Webcam"), func() {}
	}
	v := NewViewer("Press \"Start Webcam\" for live detection", true)
	ana := NewAnalysis()
	u := &streamUI{app: a, viewer: v, ana: ana}
	var cams []Camera
	sel := widget.NewSelect(nil, nil)
	sel.PlaceHolder = "No camera detected"
	startCam := func() {
		i := sel.SelectedIndex()
		if len(cams) == 0 || i < 0 {
			dialog.ShowInformation("No webcam", "No camera detected. Connect one and press Rescan.", a.win)
			return
		}
		ana.Reset()
		err := u.start(camArgs(cams[i]), true, func(err error) {
			if err != nil {
				dialog.ShowError(err, a.win)
			}
			a.status.SetText("Webcam stopped")
		})
		if err != nil {
			dialog.ShowError(err, a.win)
			return
		}
		a.setStatus("Live: " + cams[i].Name)
	}
	sel.OnChanged = func(string) {
		if u.running() {
			startCam()
		}
	}
	rescan := func() {
		u.stop()
		a.setStatus("Scanning cameras…")
		go func() {
			list := scanCameras()
			fyne.Do(func() {
				cams = list
				names := make([]string, len(list))
				for i, c := range list {
					names[i] = c.Name
				}
				sel.SetOptions(names)
				if len(list) > 0 {
					sel.SetSelectedIndex(0)
				} else {
					sel.ClearSelected()
				}
				a.status.SetText(fmt.Sprintf("%d camera(s) found", len(list)))
			})
		}()
	}
	a.onStart = append(a.onStart, rescan)

	startBtn := btn("Start Webcam", theme.MediaPlayIcon(), widget.SuccessImportance, startCam)
	swapBtn := btn("Swap Cam", theme.ViewRefreshIcon(), widget.HighImportance, func() {
		if len(cams) < 2 {
			dialog.ShowInformation("Swap camera", "Only one camera available. Connect another and press Rescan.", a.win)
			return
		}
		sel.SetSelectedIndex((sel.SelectedIndex() + 1) % len(cams))
	})
	stopBtn := btn("Stop", theme.MediaStopIcon(), widget.WarningImportance, func() {
		u.stop()
		a.setStatus("Webcam stopped")
	})
	capBtn := btn("Capture", theme.MediaPhotoIcon(), widget.MediumImportance, func() {
		a.saveRGBA(u.last, "capture_"+time.Now().Format("20060102_150405")+".png")
	})
	rescanBtn := btn("Rescan", theme.SearchIcon(), widget.MediumImportance, rescan)
	clearBtn := btn("Clear", theme.DeleteIcon(), widget.DangerImportance, func() {
		u.stop()
		u.last = nil
		v.Clear()
		ana.Reset()
		a.setStatus("Cleared")
	})
	top := container.NewVBox(toolbar(startBtn, swapBtn, stopBtn, capBtn, rescanBtn, clearBtn), container.NewBorder(nil, nil, widget.NewLabel("Camera:"), nil, sel))
	return a.tabLayout(top, v.Box, ana), u.stop
}

// ── Folder tab ──

func (a *App) buildFolderTab() fyne.CanvasObject {
	var (
		files   []fyne.URI
		folder  fyne.ListableURI
		srcs    [4]image.Image
		names   [4]string
		results [4]*image.RGBA
		gen     int
	)
	var cards [4]*widget.Card
	var viewers [4]*Viewer
	cells := make([]fyne.CanvasObject, 4)
	for i := range cards {
		viewers[i] = NewViewer(fmt.Sprintf("Slot %d", i+1), false)
		cards[i] = widget.NewCard(fmt.Sprintf("Slot %d", i+1), "", viewers[i].Box)
		cells[i] = cards[i]
	}
	grid := container.NewGridWithColumns(2, cells...)
	ana := NewAnalysis()
	info := widget.NewLabel("No folder selected")
	imgExt := map[string]bool{".jpg": true, ".jpeg": true, ".png": true, ".bmp": true, ".webp": true, ".gif": true}

	process := func() {
		gen++
		g := gen
		cur, nm := srcs, names
		a.setStatus("Running inference…")
		go func() {
			var all []Detection
			total := 0.0
			for i := 0; i < 4; i++ {
				if cur[i] == nil {
					continue
				}
				dets, ms, err := a.detect(cur[i])
				if err != nil {
					fyne.Do(func() { dialog.ShowError(err, a.win); a.status.SetText("Error") })
					return
				}
				res := annotate(cur[i], dets, a.names())
				all = append(all, dets...)
				total += ms
				i, n, m := i, len(dets), ms
				fyne.Do(func() {
					if g != gen {
						return
					}
					results[i] = res
					viewers[i].Show(res)
					cards[i].SetSubTitle(fmt.Sprintf("%d objects  |  %.0f ms  |  %d x %d", n, m, res.Rect.Dx(), res.Rect.Dy()))
				})
			}
			fyne.Do(func() {
				if g != gen {
					return
				}
				ana.Update(all, a.names(), total)
				a.status.SetText(fmt.Sprintf("Folder: %d objects across %d images (%.0f ms total)", len(all), len(nm), total))
			})
		}()
	}
	a.onConf = append(a.onConf, func() {
		if srcs[0] != nil || srcs[1] != nil || srcs[2] != nil || srcs[3] != nil {
			process()
		}
	})

	shuffle := func() {
		if len(files) == 0 {
			dialog.ShowInformation("No folder", "Select a folder containing images first.", a.win)
			return
		}
		gen++
		g := gen
		perm := rand.Perm(len(files))
		n := min(4, len(files))
		pick := make([]fyne.URI, n)
		for i := range pick {
			pick[i] = files[perm[i]]
		}
		a.setStatus("Loading images…")
		go func() {
			var imgs [4]image.Image
			var nms [4]string
			for i, u := range pick {
				nms[i] = u.Name()
				if r, err := storage.Reader(u); err == nil {
					img, _, derr := image.Decode(r)
					r.Close()
					if derr == nil {
						imgs[i] = img
					}
				}
			}
			fyne.Do(func() {
				if g != gen {
					return
				}
				srcs, names = imgs, nms
				for i := 0; i < 4; i++ {
					results[i] = nil
					cards[i].SetSubTitle("")
					if nms[i] == "" {
						cards[i].SetTitle(fmt.Sprintf("Slot %d", i+1))
						viewers[i].Clear()
						continue
					}
					if imgs[i] == nil {
						cards[i].SetTitle(nms[i] + "  (unreadable)")
						viewers[i].Clear()
						continue
					}
					cards[i].SetTitle(nms[i])
					viewers[i].Show(imgs[i])
				}
				ana.Reset()
				process()
			})
		}()
	}

	selectBtn := btn("Select Folder", theme.FolderOpenIcon(), widget.HighImportance, func() {
		fd := dialog.NewFolderOpen(func(lu fyne.ListableURI, err error) {
			if err != nil {
				dialog.ShowError(err, a.win)
				return
			}
			if lu == nil {
				return
			}
			list, err := lu.List()
			if err != nil {
				dialog.ShowError(err, a.win)
				return
			}
			files = files[:0]
			for _, f := range list {
				if imgExt[strings.ToLower(f.Extension())] {
					files = append(files, f)
				}
			}
			folder = lu
			info.SetText(fmt.Sprintf("%s  |  %d images", lu.Name(), len(files)))
			if len(files) == 0 {
				dialog.ShowInformation("Empty folder", "No supported images (jpg, png, bmp, webp, gif) found.", a.win)
				return
			}
			shuffle()
		}, a.win)
		if !isMobile() {
			fd.Resize(fyne.NewSize(900, 620))
		}
		fd.Show()
	})
	shuffleBtn := btn("Shuffle 4 Images", theme.ViewRefreshIcon(), widget.SuccessImportance, shuffle)
	saveBtn := btn("Save Result", theme.DocumentSaveIcon(), widget.WarningImportance, func() {
		if results[0] == nil && results[1] == nil && results[2] == nil && results[3] == nil {
			dialog.ShowInformation("Nothing to save", "Run a folder inference first.", a.win)
			return
		}
		fd := dialog.NewFolderOpen(func(lu fyne.ListableURI, err error) {
			if err != nil {
				dialog.ShowError(err, a.win)
				return
			}
			if lu == nil {
				return
			}
			saved := 0
			for i, r := range results {
				if r == nil {
					continue
				}
				base := strings.TrimSuffix(names[i], filepath.Ext(names[i]))
				child, err := storage.Child(lu, base+"_result.png")
				if err != nil {
					continue
				}
				w, err := storage.Writer(child)
				if err != nil {
					continue
				}
				if png.Encode(w, r) == nil {
					saved++
				}
				w.Close()
			}
			a.setStatus(fmt.Sprintf("Saved %d result image(s) to %s", saved, lu.Name()))
		}, a.win)
		if !isMobile() {
			fd.Resize(fyne.NewSize(900, 620))
		}
		fd.Show()
	})
	clearBtn := btn("Clear", theme.DeleteIcon(), widget.DangerImportance, func() {
		gen++
		srcs, names, results = [4]image.Image{}, [4]string{}, [4]*image.RGBA{}
		for i := 0; i < 4; i++ {
			cards[i].SetTitle(fmt.Sprintf("Slot %d", i+1))
			cards[i].SetSubTitle("")
			viewers[i].Clear()
		}
		ana.Reset()
		a.setStatus("Cleared")
	})
	_ = folder
	top := container.NewVBox(toolbar(selectBtn, shuffleBtn, saveBtn, clearBtn), info)
	return a.tabLayout(top, grid, ana)
}

// ── Header / confidence / assembly ──

func (a *App) buildHeader() fyne.CanvasObject {
	bg := canvas.NewHorizontalGradient(color.NRGBA{124, 58, 237, 255}, color.NRGBA{244, 63, 94, 255})
	t := canvas.NewText(brandTitle, color.White)
	t.TextSize = 22
	t.TextStyle = fyne.TextStyle{Bold: true}
	st := canvas.NewText(appTitle, color.NRGBA{255, 255, 255, 225})
	st.TextSize = 14
	a.modelLbl = widget.NewLabel("Model: not loaded")
	a.modelLbl.Truncation = fyne.TextTruncateEllipsis
	loadBtn := btn("Load Model", theme.FolderOpenIcon(), widget.WarningImportance, a.pickModel)
	actions := []fyne.CanvasObject{loadBtn}
	if !isMobile() {
		actions = append(actions, btn("Fullscreen (F11)", theme.ViewFullScreenIcon(), widget.MediumImportance, func() {
			a.win.SetFullScreen(!a.win.FullScreen())
		}))
	}
	titles := container.NewVBox(t, st)
	var row fyne.CanvasObject
	if isMobile() {
		row = container.NewVBox(titles, container.NewBorder(nil, nil, nil, loadBtn, a.modelLbl))
	} else {
		row = container.NewBorder(nil, nil, titles, container.NewHBox(actions...), container.NewPadded(a.modelLbl))
	}
	return container.NewStack(bg, container.NewPadded(row))
}

func (a *App) buildConfRow(s *widget.Slider) fyne.CanvasObject {
	bg := canvas.NewRectangle(color.NRGBA{24, 28, 52, 255})
	bg.CornerRadius = 10
	val := widget.NewLabelWithStyle("0.30", fyne.TextAlignCenter, fyne.TextStyle{Bold: true})
	s.OnChanged = func(f float64) {
		f = math.Round(f*20) / 20
		a.mu.Lock()
		a.confV = float32(f)
		a.mu.Unlock()
		val.SetText(fmt.Sprintf("%.2f", f))
	}
	s.OnChangeEnded = func(float64) {
		for _, fn := range a.onConf {
			fn()
		}
	}
	title := widget.NewLabelWithStyle("Confidence Threshold", fyne.TextAlignLeading, fyne.TextStyle{Bold: true})
	return container.NewStack(bg, container.NewPadded(container.NewBorder(nil, nil, title, val, s)))
}

func (a *App) buildUI() fyne.CanvasObject {
	a.status = widget.NewLabel("Starting…")
	slider := widget.NewSlider(0.1, 0.9)
	slider.Step = 0.05
	slider.SetValue(defaultConf)

	header := a.buildHeader()
	confRow := a.buildConfRow(slider)
	imgTab := a.buildImageTab()
	vidTab, stopVid := a.buildVideoTab()
	camTab, stopCam := a.buildWebcamTab()
	fldTab := a.buildFolderTab()

	iItem := container.NewTabItemWithIcon("Image", theme.FileImageIcon(), imgTab)
	vItem := container.NewTabItemWithIcon("Video", theme.MediaVideoIcon(), vidTab)
	cItem := container.NewTabItemWithIcon("Webcam", theme.MediaPhotoIcon(), camTab)
	fItem := container.NewTabItemWithIcon("Folder", theme.FolderOpenIcon(), fldTab)
	tabs := container.NewAppTabs(iItem, vItem, cItem, fItem)
	if isMobile() {
		tabs.SetTabLocation(container.TabLocationBottom)
	}
	tabs.OnSelected = func(ti *container.TabItem) {
		if ti != vItem {
			stopVid()
		}
		if ti != cItem {
			stopCam()
		}
	}
	a.stopAll = func() { stopVid(); stopCam() }

	sbBg := canvas.NewRectangle(color.NRGBA{22, 26, 48, 255})
	right := widget.NewLabelWithStyle("Makers  |  Go + Fyne + ONNX Runtime", fyne.TextAlignTrailing, fyne.TextStyle{Italic: true})
	statusBar := container.NewStack(sbBg, container.NewPadded(container.NewBorder(nil, nil, nil, right, a.status)))
	return container.NewBorder(container.NewVBox(header, container.NewPadded(confRow)), statusBar, nil, nil, tabs)
}

func main() {
	a := &App{confV: defaultConf}
	a.fa = app.NewWithID("com.makers.yolo.fyne")
	a.fa.Settings().SetTheme(&makersTheme{})
	a.win = a.fa.NewWindow(appTitle)
	a.win.SetMaster()
	a.ortErr = initORT()
	a.win.SetContent(a.buildUI())
	a.win.Resize(fyne.NewSize(1366, 860))

	if !isMobile() {
		a.win.CenterOnScreen()
		a.win.Canvas().SetOnTypedKey(func(e *fyne.KeyEvent) {
			switch e.Name {
			case fyne.KeyF11:
				a.win.SetFullScreen(!a.win.FullScreen())
			case fyne.KeyEscape:
				if a.win.FullScreen() {
					a.win.SetFullScreen(false)
				}
			}
		})
	}

	a.fa.Lifecycle().SetOnStarted(func() {
		if !isMobile() {
			// Newer Fyne/GLFW builds may expose Maximize(); otherwise fall back to fullscreen.
			if m, ok := any(a.win).(interface{ Maximize() }); ok {
				m.Maximize()
			} else if startFullScreen {
				fyne.Do(func() { a.win.SetFullScreen(true) })
			}
		}
		for _, fn := range a.onStart {
			fn()
		}
		if a.ortErr != nil {
			dialog.ShowError(fmt.Errorf("ONNX Runtime failed to initialise:\n%v\n\nPlace onnxruntime.dll / libonnxruntime.so next to the app or set ONNXRUNTIME_LIB.", a.ortErr), a.win)
		}
		go a.autoLoadModel()
	})
	a.fa.Lifecycle().SetOnStopped(func() {
		if a.stopAll != nil {
			a.stopAll()
		}
	})
	a.win.ShowAndRun()
}
