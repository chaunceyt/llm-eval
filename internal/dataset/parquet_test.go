package dataset

import (
	"bytes"
	"encoding/binary"
	"reflect"
	"testing"
)

func TestLebZigzagVectors(t *testing.T) {
	var pos int
	v, err := lebU64([]byte{0xAC, 0x02}, &pos)
	if err != nil || v != 300 || pos != 2 {
		t.Fatalf("lebU64(0xAC 0x02) = %d, %d, %v; want 300, 2, nil", v, pos, err)
	}
	pos = 0
	v, err = lebU64([]byte{0x01}, &pos)
	if err != nil || v != 1 {
		t.Fatalf("lebU64(0x01) = %d, %v; want 1, nil", v, err)
	}
	// zigzag: encoded 2 -> 1, encoded 3 -> -2
	tt := &pqThrift{data: []byte{0x02}}
	if z, err := tt.zigzag(); err != nil || z != 1 {
		t.Fatalf("zigzag(0x02) = %d, %v; want 1, nil", z, err)
	}
	tt = &pqThrift{data: []byte{0x03}}
	if z, err := tt.zigzag(); err != nil || z != -2 {
		t.Fatalf("zigzag(0x03) = %d, %v; want -2, nil", z, err)
	}
	tt = &pqThrift{data: []byte{0xD8, 0x04}}
	if z, err := tt.zigzag(); err != nil || z != 300 {
		t.Fatalf("zigzag(0xD8 0x04) = %d, %v; want 300, nil", z, err)
	}
}

func TestSnappyVectors(t *testing.T) {
	// extended-literal vectors: tags 0xF0/0xF4/0xFC carry 1/2/4-byte
	// little-endian extensions whose value plus one is the literal length.
	ext1 := append([]byte{0x41, 0xF0, 0x40}, bytes.Repeat([]byte{'x'}, 65)...)
	ext2 := append([]byte{0x41, 0xF4, 0x40, 0x00}, bytes.Repeat([]byte{'y'}, 65)...)
	ext4 := append([]byte{0x41, 0xFC, 0x40, 0x00, 0x00, 0x00}, bytes.Repeat([]byte{'z'}, 65)...)
	// copy4 vector: literal "AB", then a 14-byte copy at offset 2.
	c4Src := append([]byte{0x10, 0x04, 'A', 'B', 0x37, 0x02, 0x00, 0x00, 0x00}, bytes.Repeat([]byte("AB"), 7)...)
	cases := []struct {
		name string
		src  []byte
		want string
	}{
		{"literal", []byte{0x05, 0x10, 'h', 'e', 'l', 'l', 'o'}, "hello"},
		{"copy1", []byte{0x09, 0x08, 'A', 'B', 'C', 0x09, 0x03}, "ABCABCABC"},
		{"copy4", c4Src, "ABABABABABABABAB"},
		{"extended literal 1", ext1, string(bytes.Repeat([]byte{'x'}, 65))},
		{"extended literal 2", ext2, string(bytes.Repeat([]byte{'y'}, 65))},
		{"extended literal 4", ext4, string(bytes.Repeat([]byte{'z'}, 65))},
	}
	for _, tc := range cases {
		got, err := pqSnappyDecompress(tc.src)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if string(got) != tc.want {
			t.Fatalf("%s: got %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestLz4Vectors(t *testing.T) {
	got, err := pqLz4BlockDecompress([]byte{0x20, 'A', 'B', 0x02, 0x00}, 6)
	if err != nil || string(got) != "ABABAB" {
		t.Fatalf("lz4 vector 1: %q, %v", got, err)
	}
	got, err = pqLz4BlockDecompress([]byte{0x13, 'A', 0x01, 0x00}, 8)
	if err != nil || string(got) != "AAAAAAAA" {
		t.Fatalf("lz4 vector 2: %q, %v", got, err)
	}
}

func TestRleHybridVectors(t *testing.T) {
	got, err := pqRleHybrid([]byte{0x0A, 0x07}, 1)
	if err != nil || !reflect.DeepEqual(got, []int64{7, 7, 7, 7, 7}) {
		t.Fatalf("rle run: %v, %v", got, err)
	}
	got, err = pqRleHybrid([]byte{0x03, 0x0A}, 1)
	if err != nil || !reflect.DeepEqual(got, []int64{0, 1, 0, 1, 0, 0, 0, 0}) {
		t.Fatalf("bit-packed run: %v, %v", got, err)
	}
	got, err = pqRleHybrid([]byte{0x06, 0x00, 0x03, 0x01}, 1)
	if err != nil || !reflect.DeepEqual(got, []int64{0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}) {
		t.Fatalf("mixed runs: %v, %v", got, err)
	}
	// multi-byte width: one bit-packed group of eight 16-bit values
	got, err = pqRleHybrid([]byte{0x03, 0x01, 0x00, 0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, 16)
	if err != nil || !reflect.DeepEqual(got, []int64{0x0001, 0x0102, 0, 0, 0, 0, 0, 0}) {
		t.Fatalf("16-bit packed: %v, %v", got, err)
	}
}

// synRLE emits a hybrid level stream as maximal RLE runs at the given width.
func synRLE(t *testing.T, levels []int64, width int) []byte {
	t.Helper()
	valueBytes := (width + 7) / 8
	var out []byte
	i := 0
	for i < len(levels) {
		j := i
		for j < len(levels) && levels[j] == levels[i] {
			j++
		}
		h := uint64(j-i) << 1
		for h >= 0x80 {
			out = append(out, byte(h)|0x80)
			h >>= 7
		}
		out = append(out, byte(h))
		v := make([]byte, valueBytes)
		for b := 0; b < valueBytes; b++ {
			v[b] = byte(levels[i] >> (8 * b))
		}
		out = append(out, v...)
		i = j
	}
	return out
}

// synPage assembles a v1 data page payload: length-prefixed sections then
// the value section.
func synPage(sec1, sec2, values []byte) []byte {
	out := make([]byte, 0, len(sec1)+len(sec2)+len(values)+8)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(sec1)))
	out = append(out, sec1...)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(sec2)))
	out = append(out, sec2...)
	out = append(out, values...)
	return out
}

// synPlainInt32 renders PLAIN-encoded int32 values.
func synPlainInt32(vs ...int64) []byte {
	var out []byte
	for _, v := range vs {
		out = binary.LittleEndian.AppendUint32(out, uint32(v))
	}
	return out
}

func TestSyntheticListWalk(t *testing.T) {
	leaf := pqLeaf{name: "syn", fullPath: []string{"syn", "list", "element"}, physical: pqTypeInt32, maxDef: 3, maxRep: 1}
	cases := []struct {
		name   string
		def    []int64
		rep    []int64
		values []any
		want   []any
	}{
		{"multi-element rows", []int64{3, 3, 3}, []int64{0, 1, 0}, []any{int64(1), int64(2), int64(3)}, []any{[]any{int64(1), int64(2)}, []any{int64(3)}}},
		{"adjacent single-element rows", []int64{3, 3}, []int64{0, 0}, []any{int64(7), int64(8)}, []any{[]any{int64(7)}, []any{int64(8)}}},
		{"null and empty markers", []int64{0, 2, 3, 3}, []int64{0, 0, 0, 1}, []any{int64(5), int64(6)}, []any{nil, []any{}, []any{int64(5), int64(6)}}},
		{"all-null markers", []int64{0, 0}, []int64{0, 0}, nil, []any{nil, nil}},
	}
	for _, tc := range cases {
		out, err := pqAssembleRows(leaf, len(tc.def), tc.def, tc.rep, tc.values)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !reflect.DeepEqual(out, tc.want) {
			t.Fatalf("%s: got %v, want %v", tc.name, out, tc.want)
		}
	}
	bad := []struct {
		name   string
		def    []int64
		rep    []int64
		values []any
	}{
		{"repetition above maximum", []int64{3}, []int64{2}, []any{int64(1)}},
		{"continuation outside a row", []int64{3, 3}, []int64{1, 0}, []any{int64(1), int64(2)}},
		{"null element", []int64{3, 2, 3}, []int64{0, 1, 0}, []any{int64(1), int64(2)}},
		{"value shortage", []int64{3, 3}, []int64{0, 1}, []any{int64(1)}},
	}
	for _, tc := range bad {
		if _, err := pqAssembleRows(leaf, len(tc.def), tc.def, tc.rep, tc.values); err == nil {
			t.Fatalf("%s: expected an explicit error", tc.name)
		}
	}
}

func TestSyntheticFlatWalk(t *testing.T) {
	leaf := pqLeaf{name: "syn", fullPath: []string{"syn"}, physical: pqTypeInt32, maxDef: 1, maxRep: 0}
	out, err := pqAssembleRows(leaf, 3, []int64{1, 0, 1}, nil, []any{int64(9), int64(8)})
	if err != nil {
		t.Fatalf("flat walk: %v", err)
	}
	want := []any{int64(9), nil, int64(8)}
	if !reflect.DeepEqual(out, want) {
		t.Fatalf("flat walk: got %v, want %v", out, want)
	}
}

func TestSyntheticLevelOrderings(t *testing.T) {
	leaf := pqLeaf{name: "syn", fullPath: []string{"syn", "list", "element"}, physical: pqTypeInt32, maxDef: 3, maxRep: 1}
	hdr := &pqDataPageHeader{numValues: 3, encoding: pqEncodingPlain, defLevelEnc: pqEncodingBitPacked, repLevelEnc: pqEncodingBitPacked}
	def := []int64{0, 3, 3}
	rep := []int64{0, 0, 1}
	values := synPlainInt32(9, 10)
	want := []any{nil, []any{int64(9), int64(10)}}

	// Observed writer ordering: repetition levels first.
	out, err := pqDecodeDataPageV1(leaf, synPage(synRLE(t, rep, 1), synRLE(t, def, 2), values), hdr, nil)
	if err != nil {
		t.Fatalf("repetition-first: %v", err)
	}
	if !reflect.DeepEqual(out, want) {
		t.Fatalf("repetition-first: got %v, want %v", out, want)
	}

	// Spec ordering: definition levels first. Must reconcile to identical
	// rows.
	out, err = pqDecodeDataPageV1(leaf, synPage(synRLE(t, def, 2), synRLE(t, rep, 1), values), hdr, nil)
	if err != nil {
		t.Fatalf("definition-first: %v", err)
	}
	if !reflect.DeepEqual(out, want) {
		t.Fatalf("definition-first: got %v, want %v", out, want)
	}

	// Unreconcilable sections fail explicitly.
	if _, err := pqDecodeDataPageV1(leaf, synPage([]byte{0xFF, 0xFF}, []byte{0x00}, values), hdr, nil); err == nil {
		t.Fatalf("garbage sections: expected an explicit error")
	}
}

// TestSyntheticNestedWalk pins the depth-2 (maxRep=2) reconstruction:
// continuation across element and row boundaries, marker shapes, and the
// repetition-first preference where both role assignments reconcile.
func TestSyntheticNestedWalk(t *testing.T) {
	leaf := pqLeaf{name: "syn", fullPath: []string{"syn", "list", "item", "list", "element"}, physical: pqTypeInt32, maxDef: 5, maxRep: 2}
	hdr := &pqDataPageHeader{numValues: 9, encoding: pqEncodingPlain, defLevelEnc: pqEncodingBitPacked, repLevelEnc: pqEncodingBitPacked}
	def := []int64{5, 5, 5, 5, 0, 2, 4, 3, 5}
	rep := []int64{0, 2, 1, 2, 0, 0, 1, 1, 1}
	values := synPlainInt32(10, 11, 12, 13, 14)
	// valEl wraps present values into the element shape; the markers pin the
	// absent-struct, null-entry, and empty-inner-list shapes.
	valEl := func(vs ...int64) []any {
		inner := make([]any, 0, len(vs))
		for _, v := range vs {
			inner = append(inner, v)
		}
		return []any{inner}
	}
	absent := []any{nil}
	nullEl := []any{[]any{nil}}
	emptyEl := []any{[]any{}}
	want := []any{
		[]any{valEl(10, 11), valEl(12, 13)},
		nil,
		[]any{absent, nullEl, emptyEl, valEl(14)},
	}
	out, err := pqDecodeDataPageV1(leaf, synPage(synRLE(t, rep, 2), synRLE(t, def, 3), values), hdr, nil)
	if err != nil {
		t.Fatalf("nested walk: %v", err)
	}
	if !reflect.DeepEqual(out, want) {
		t.Fatalf("nested walk: got %v, want %v", out, want)
	}

	// A continuation into an empty inner list extends that list.
	hdr2 := &pqDataPageHeader{numValues: 2, encoding: pqEncodingPlain, defLevelEnc: pqEncodingBitPacked, repLevelEnc: pqEncodingBitPacked}
	out, err = pqDecodeDataPageV1(leaf, synPage(synRLE(t, []int64{0, 2}, 2), synRLE(t, []int64{3, 5}, 3), synPlainInt32(7)), hdr2, nil)
	if err != nil {
		t.Fatalf("nested empty-list continuation: %v", err)
	}
	if !reflect.DeepEqual(out, []any{[]any{[]any{[]any{int64(7)}}}}) {
		t.Fatalf("nested empty-list continuation: got %v", out)
	}

	// Marker-only page where both role assignments reconcile: the
	// repetition-first reading wins, marking every position a nil row.
	hdr3 := &pqDataPageHeader{numValues: 4, encoding: pqEncodingPlain, defLevelEnc: pqEncodingBitPacked, repLevelEnc: pqEncodingBitPacked}
	out, err = pqDecodeDataPageV1(leaf, synPage(synRLE(t, make([]int64, 4), 2), synRLE(t, make([]int64, 4), 3), nil), hdr3, nil)
	if err != nil {
		t.Fatalf("nested tie: %v", err)
	}
	if !reflect.DeepEqual(out, []any{nil, nil, nil, nil}) {
		t.Fatalf("nested tie: got %v", out)
	}
}

func TestSyntheticNestedWalkErrors(t *testing.T) {
	leaf := pqLeaf{name: "syn", fullPath: []string{"syn", "list", "item", "list", "element"}, physical: pqTypeInt32, maxDef: 5, maxRep: 2}
	cases := []struct {
		name string
		def  []int64
		rep  []int64
		vals []any
	}{
		{"repetition above maximum", []int64{5}, []int64{3}, []any{int64(1)}},
		{"inner continuation outside a row", []int64{5}, []int64{2}, []any{int64(1)}},
		{"inner continuation into an absent struct", []int64{5, 2, 5}, []int64{0, 1, 2}, []any{int64(1)}},
		{"value shortage", []int64{5, 5}, []int64{0, 2}, []any{}},
		{"unconsumed values", []int64{5}, []int64{0}, []any{int64(1), int64(2)}},
		{"unsupported definition in continuation", []int64{5, 3}, []int64{0, 2}, []any{int64(1)}},
	}
	for _, tc := range cases {
		if _, err := pqAssembleRows(leaf, len(tc.def), tc.def, tc.rep, tc.vals); err == nil {
			t.Fatalf("%s: expected an explicit error", tc.name)
		}
	}
}
