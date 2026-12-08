package dataset

// Parquet reading for local dataset exports. Pure standard library, per the
// project's no-external-dependency constraint. The supported surface is what
// flat-table tooling (parquet-cpp/Arrow) writes: flat schemas plus columns of
// list shape — a repeated field of width one, including Arrow's LIST logical
// type — physical types boolean/int32/int64/int96/float/double/
// byte-array/fixed-len-byte-array, codecs uncompressed/snappy/gzip/lz4,
// encodings plain/plain-dictionary/rle/rle-dictionary/byte-stream-split, and
// both v1 and v2 data pages. Writers vary in the ordering of the
// repetition-level and definition-level sections within list-column pages;
// both orderings are reconciled by value-count and value-range validation,
// with the observed Arrow/parquet-cpp ordering (repetition levels first)
// winning ties. Struct-typed nesting and repeated groups spanning multiple
// primitive leaves are flattened on the fly into one column per primitive
// descendant: required-struct nesting keeps scalar values, repeated-struct
// columns become parallel list columns aligned by element index, and nested
// repetition becomes nested list columns. Flattening drops only the grouping
// between a repeated struct's fields within one element, which dataset
// loaders do not consume.

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/bits"
	"strings"
)

// ---- parquet.thrift enum values ------------------------------------------

const (
	pqTypeBoolean      = iota // 0
	pqTypeInt32               // 1
	pqTypeInt64               // 2
	pqTypeInt96               // 3
	pqTypeFloat               // 4
	pqTypeDouble              // 5
	pqTypeByteArray           // 6
	pqTypeFixedLenByte        // 7
)

const (
	pqRepetitionRequired = iota // 0
	pqRepetitionOptional        // 1
	pqRepetitionRepeated        // 2
)

// converted-type values this reader acts on.
const (
	pqConvertedNone = 0
	pqConvertedUTF8 = 1
	pqConvertedU8   = 11
	pqConvertedU16  = 12
	pqConvertedU32  = 13
	pqConvertedU64  = 14
)

const (
	pqCodecUncompressed = iota // 0
	pqCodecSnappy              // 1
	pqCodecGzip                // 2
	pqCodecLz4                 // 5
)

const (
	pqEncodingPlain           = 0
	pqEncodingPlainDict       = 1
	pqEncodingRle             = 2
	pqEncodingBitPacked       = 3
	pqEncodingByteStreamSplit = 7
	pqEncodingRleDict         = 8
)

const (
	pqPageData       = iota // 0
	pqPageIndex             // 1
	pqPageDictionary        // 2
	pqPageDataV2            // 3
)

// pqLogicalString is the LogicalType union variant id carrying STRING.
const pqLogicalString = 1

// ---- thrift compact protocol ---------------------------------------------

// Thrift compact type codes.
const (
	tStop      = iota // 0
	tBoolTrue         // 1
	tBoolFalse        // 2
	tByte             // 3
	tI16              // 4
	tI32              // 5
	tI64              // 6
	tDouble           // 7
	tBinary           // 8
	tList             // 9
	tSet              // 10
	tMap              // 11
	tStruct           // 12
)

// pqThrift walks a thrift compact-protocol byte stream.
type pqThrift struct {
	data []byte
	pos  int
}

func (t *pqThrift) eof() bool { return t.pos >= len(t.data) }

func (t *pqThrift) byte() (byte, error) {
	if t.pos >= len(t.data) {
		return 0, fmt.Errorf("thrift: unexpected end of data")
	}
	b := t.data[t.pos]
	t.pos++
	return b, nil
}

func (t *pqThrift) bytes(n int) ([]byte, error) {
	if n < 0 || t.pos+n > len(t.data) {
		return nil, fmt.Errorf("thrift: short read")
	}
	b := t.data[t.pos : t.pos+n]
	t.pos += n
	return b, nil
}

// lebU64 decodes an unsigned little-endian base-128 varint at *pos.
func lebU64(src []byte, pos *int) (uint64, error) {
	var v uint64
	for i := 0; ; i++ {
		if i > 9 || *pos >= len(src) {
			return 0, fmt.Errorf("thrift: varint overrun")
		}
		b := src[*pos]
		*pos++
		v |= uint64(b&0x7F) << (7 * i)
		if b&0x80 == 0 {
			return v, nil
		}
	}
}

func (t *pqThrift) varint() (uint64, error) { return lebU64(t.data, &t.pos) }

// zigzag decodes a zigzag-encoded signed integer (varint transport).
func (t *pqThrift) zigzag() (int64, error) {
	u, err := t.varint()
	if err != nil {
		return 0, err
	}
	return int64(u>>1) ^ -int64(u&1), nil
}

// blob decodes a length-prefixed binary.
func (t *pqThrift) blob() ([]byte, error) {
	n, err := t.varint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(t.data)-t.pos) {
		return nil, fmt.Errorf("thrift: short read")
	}
	b, err := t.bytes(int(n))
	if err != nil {
		return nil, err
	}
	return b, nil
}

// field reads the next struct field header. It reports stop=true at a struct
// terminator. lastID carries the running field id for delta-encoded headers.
func (t *pqThrift) field(lastID int) (id int, typeCode byte, stop bool, err error) {
	b, err := t.byte()
	if err != nil {
		return 0, 0, false, err
	}
	if b == 0 {
		return 0, 0, true, nil
	}
	tc := b & 0x0F
	delta := int(b >> 4)
	if delta == 0 {
		tc2, err := t.byte()
		if err != nil {
			return 0, 0, false, err
		}
		id64, err := t.zigzag()
		if err != nil {
			return 0, 0, false, err
		}
		return int(id64), tc2, false, nil
	}
	return lastID + delta, tc, false, nil
}

// skipValue consumes one value of the given type code.
func (t *pqThrift) skipValue(tc byte) error {
	switch tc {
	case tStop:
		return fmt.Errorf("thrift: bare stop byte")
	case tBoolTrue, tBoolFalse:
		return nil
	case tByte:
		_, err := t.byte()
		return err
	case tI16, tI32, tI64:
		_, err := t.varint()
		return err
	case tDouble:
		_, err := t.bytes(8)
		return err
	case tBinary:
		_, err := t.blob()
		return err
	case tList, tSet:
		hdr, err := t.byte()
		if err != nil {
			return err
		}
		size := int(hdr >> 4)
		elem := hdr & 0x0F
		if size == 15 {
			u, err := t.varint()
			if err != nil {
				return err
			}
			size = int(u)
		}
		for i := 0; i < size; i++ {
			if err := t.skipValue(elem); err != nil {
				return err
			}
		}
		return nil
	case tMap:
		u, err := t.varint()
		if err != nil {
			return err
		}
		size := int(u)
		if size == 0 {
			return nil
		}
		kv, err := t.byte()
		if err != nil {
			return err
		}
		for i := 0; i < size; i++ {
			if err := t.skipValue(kv >> 4); err != nil {
				return err
			}
			if err := t.skipValue(kv & 0x0F); err != nil {
				return err
			}
		}
		return nil
	case tStruct:
		var lastID int
		for {
			id, tc2, stop, err := t.field(lastID)
			if err != nil {
				return err
			}
			if stop {
				return nil
			}
			lastID = id
			if err := t.skipValue(tc2); err != nil {
				return err
			}
		}
	default:
		return fmt.Errorf("thrift: unknown type code %d", tc)
	}
}

// listHead decodes a list/set header, returning element count and type code.
func (t *pqThrift) listHead() (int, byte, error) {
	hdr, err := t.byte()
	if err != nil {
		return 0, 0, err
	}
	size := int(hdr >> 4)
	if size == 15 {
		u, err := t.varint()
		if err != nil {
			return 0, 0, err
		}
		size = int(u)
	}
	return size, hdr & 0x0F, nil
}

// ---- metadata structs -----------------------------------------------------

type pqSchemaNode struct {
	name        string
	physical    int32
	hasType     bool // the type field was present (boolean is type 0)
	typeLength  int32
	repetition  int32
	numChildren int32
	converted   int32
	logicalVar  int // LogicalType union variant id, 0 when absent
}

type pqColumnMeta struct {
	physical            int32
	pathInSchema        []string
	codec               int32
	numValues           int64
	totalCompressedSize int64
	dataPageOffset      int64
	dictPageOffset      int64
}

type pqColumnChunk struct {
	meta *pqColumnMeta
}

type pqRowGroup struct {
	columns []pqColumnChunk
}

type pqFileMeta struct {
	schema    []pqSchemaNode
	numRows   int64
	rowGroups []pqRowGroup
}

func parsePQFileMeta(t *pqThrift) (*pqFileMeta, error) {
	var fm pqFileMeta
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 2: // schema: list<SchemaElement> (preorder flattening)
			n, elem, err := t.listHead()
			if err != nil || elem != tStruct {
				return nil, fmt.Errorf("parquet: malformed schema list")
			}
			for i := 0; i < n; i++ {
				node, err := parsePQSchemaNode(t)
				if err != nil {
					return nil, err
				}
				fm.schema = append(fm.schema, *node)
			}
		case 3: // num_rows
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			fm.numRows = v
		case 4: // row_groups: list<RowGroup>
			n, elem, err := t.listHead()
			if err != nil || elem != tStruct {
				return nil, fmt.Errorf("parquet: malformed row group list")
			}
			for i := 0; i < n; i++ {
				g, err := parsePQRowGroup(t)
				if err != nil {
					return nil, err
				}
				fm.rowGroups = append(fm.rowGroups, *g)
			}
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	if len(fm.schema) == 0 {
		return nil, fmt.Errorf("parquet: empty schema")
	}
	return &fm, nil
}

func parsePQSchemaNode(t *pqThrift) (*pqSchemaNode, error) {
	var n pqSchemaNode
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // type
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			n.physical = int32(v)
			n.hasType = true
		case 2: // type_length
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			n.typeLength = int32(v)
		case 3: // repetition_type
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			n.repetition = int32(v)
		case 4: // name
			b, err := t.blob()
			if err != nil {
				return nil, err
			}
			n.name = string(b)
		case 5: // num_children
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			n.numChildren = int32(v)
		case 6: // converted_type
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			n.converted = int32(v)
		case 10: // logical_type: union — record the variant id, skip the payload
			var innerID int
			for {
				iid, itc, istop, err := t.field(innerID)
				if err != nil {
					return nil, err
				}
				if istop {
					break
				}
				innerID = iid
				if err := t.skipValue(itc); err != nil {
					return nil, err
				}
			}
			n.logicalVar = innerID
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	return &n, nil
}

func parsePQRowGroup(t *pqThrift) (*pqRowGroup, error) {
	var g pqRowGroup
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // columns: list<ColumnChunk>
			n, elem, err := t.listHead()
			if err != nil || elem != tStruct {
				return nil, fmt.Errorf("parquet: malformed column chunk list")
			}
			for i := 0; i < n; i++ {
				c, err := parsePQColumnChunk(t)
				if err != nil {
					return nil, err
				}
				g.columns = append(g.columns, *c)
			}
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	return &g, nil
}

func parsePQColumnChunk(t *pqThrift) (*pqColumnChunk, error) {
	var c pqColumnChunk
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 3: // meta_data: inline ColumnMetaData
			m, err := parsePQColumnMeta(t)
			if err != nil {
				return nil, err
			}
			c.meta = m
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	if c.meta == nil {
		return nil, fmt.Errorf("parquet: column chunk missing metadata")
	}
	return &c, nil
}

func parsePQColumnMeta(t *pqThrift) (*pqColumnMeta, error) {
	var m pqColumnMeta
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // type
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			m.physical = int32(v)
		case 3: // path_in_schema: list<string>
			n, elem, err := t.listHead()
			if err != nil || elem != tBinary {
				return nil, fmt.Errorf("parquet: malformed path_in_schema")
			}
			for i := 0; i < n; i++ {
				b, err := t.blob()
				if err != nil {
					return nil, err
				}
				m.pathInSchema = append(m.pathInSchema, string(b))
			}
		case 4: // codec
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			m.codec = int32(v)
		case 5: // num_values
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			m.numValues = v
		case 7: // total_compressed_size
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			m.totalCompressedSize = v
		case 9: // data_page_offset
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			m.dataPageOffset = v
		case 11: // dictionary_page_offset
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			m.dictPageOffset = v
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	return &m, nil
}

// page headers

type pqDataPageHeader struct {
	numValues   int32
	encoding    int32
	defLevelEnc int32
	repLevelEnc int32
}

type pqDataPageHeaderV2 struct {
	numValues     int32
	numNulls      int32
	encoding      int32
	defLevelsSize int32 // uncompressed size of the definition-levels unit
	repLevelsSize int32 // uncompressed size of the repetition-levels unit
	isCompressed  bool  // section compression flag as written
	hasCompressed bool  // the flag was present (absent means compressed)
}

type pqDictionaryPageHeader struct {
	numValues int32
}

type pqPageHeader struct {
	pageType     int32
	uncompressed int32
	compressed   int32
	dataV1       *pqDataPageHeader
	dataV2       *pqDataPageHeaderV2
	dictionary   *pqDictionaryPageHeader
}

// parsePQPageHeader parses one page header at t.pos and reports the number of
// bytes consumed.
func parsePQPageHeader(t *pqThrift) (*pqPageHeader, int, error) {
	start := t.pos
	var h pqPageHeader
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, 0, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // type
			v, err := t.zigzag()
			if err != nil {
				return nil, 0, err
			}
			h.pageType = int32(v)
		case 2: // uncompressed_page_size
			v, err := t.zigzag()
			if err != nil {
				return nil, 0, err
			}
			h.uncompressed = int32(v)
		case 3: // compressed_page_size
			v, err := t.zigzag()
			if err != nil {
				return nil, 0, err
			}
			h.compressed = int32(v)
		case 5: // data_page_header
			d, err := parsePQDataPageHeader(t)
			if err != nil {
				return nil, 0, err
			}
			h.dataV1 = d
		case 7: // dictionary_page_header
			d, err := parsePQDictionaryPageHeader(t)
			if err != nil {
				return nil, 0, err
			}
			h.dictionary = d
		case 8: // data_page_header_v2
			d, err := parsePQDataPageHeaderV2(t)
			if err != nil {
				return nil, 0, err
			}
			h.dataV2 = d
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, 0, err
			}
		}
	}
	return &h, t.pos - start, nil
}

func parsePQDataPageHeader(t *pqThrift) (*pqDataPageHeader, error) {
	var d pqDataPageHeader
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // num_values
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.numValues = int32(v)
		case 2: // encoding
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.encoding = int32(v)
		case 3: // definition_level_encoding
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.defLevelEnc = int32(v)
		case 4: // repetition_level_encoding
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.repLevelEnc = int32(v)
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	return &d, nil
}

func parsePQDataPageHeaderV2(t *pqThrift) (*pqDataPageHeaderV2, error) {
	var d pqDataPageHeaderV2
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // num_values
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.numValues = int32(v)
		case 2: // num_nulls
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.numNulls = int32(v)
		case 4: // encoding
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.encoding = int32(v)
		case 5: // definition_levels_byte_length: uncompressed size
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.defLevelsSize = int32(v)
		case 6: // repetition_levels_byte_length: uncompressed size
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.repLevelsSize = int32(v)
		case 7: // is_compressed: value embedded in the type code
			d.isCompressed = tc == tBoolTrue
			d.hasCompressed = true
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	return &d, nil
}

func parsePQDictionaryPageHeader(t *pqThrift) (*pqDictionaryPageHeader, error) {
	var d pqDictionaryPageHeader
	var lastID int
	for {
		id, tc, stop, err := t.field(lastID)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		lastID = id
		switch id {
		case 1: // num_values
			v, err := t.zigzag()
			if err != nil {
				return nil, err
			}
			d.numValues = int32(v)
		default:
			if err := t.skipValue(tc); err != nil {
				return nil, err
			}
		}
	}
	return &d, nil
}

// ---- codec decompression --------------------------------------------------

func pqCodecName(c int32) string {
	switch c {
	case pqCodecUncompressed:
		return "uncompressed"
	case pqCodecSnappy:
		return "snappy"
	case pqCodecGzip:
		return "gzip"
	case pqCodecLz4:
		return "lz4"
	default:
		return fmt.Sprintf("codec %d", c)
	}
}

// pqDecompress decompresses a complete compressed buffer. wantLen is the
// expected uncompressed length; -1 defers to the format's own length record
// (snappy's declared length, lz4's size prefix, gzip's trailer).
func pqDecompress(codec int32, src []byte, wantLen int) ([]byte, error) {
	var out []byte
	var err error
	switch codec {
	case pqCodecUncompressed:
		if wantLen >= 0 && len(src) != wantLen {
			return nil, fmt.Errorf("parquet: uncompressed size mismatch (got %d, want %d)", len(src), wantLen)
		}
		out = src
	case pqCodecSnappy:
		out, err = pqSnappyDecompress(src)
	case pqCodecGzip:
		gz, err2 := gzip.NewReader(bytes.NewReader(src))
		if err2 == nil {
			out, err = io.ReadAll(gz)
		} else {
			err = err2
		}
	case pqCodecLz4:
		// Parquet's LZ4 framing prefixes the block with a little-endian
		// uncompressed-size word; the prefix is authoritative for block
		// consumption and is cross-checked against wantLen when given.
		if len(src) < 4 {
			return nil, fmt.Errorf("parquet: lz4 page too short")
		}
		l := int(binary.LittleEndian.Uint32(src[:4]))
		if wantLen >= 0 && l != wantLen {
			return nil, fmt.Errorf("parquet: lz4 size mismatch (prefix %d, want %d)", l, wantLen)
		}
		out, err = pqLz4BlockDecompress(src[4:], l)
	}
	if err != nil {
		return nil, fmt.Errorf("parquet: decompress %s: %w", pqCodecName(codec), err)
	}
	if wantLen >= 0 && len(out) != wantLen {
		return nil, fmt.Errorf("parquet: decompressed size mismatch (got %d, want %d)", len(out), wantLen)
	}
	return out, nil
}

// pqLevelsUnitDecompress decompresses the levels unit at the front of a v2
// page payload. The compressed extent of that unit is not recorded in the
// header, so only codecs whose compressed representations self-delimit are
// served here; everything else fails explicitly.
func pqLevelsUnitDecompress(codec int32, src []byte, wantLen int) ([]byte, int, error) {
	switch codec {
	case pqCodecUncompressed:
		if wantLen > len(src) {
			return nil, 0, fmt.Errorf("parquet: levels unit overruns page")
		}
		return src[:wantLen], wantLen, nil
	case pqCodecSnappy:
		out, consumed, err := pqSnappyDecompressAt(src)
		if err != nil {
			return nil, 0, err
		}
		if len(out) != wantLen {
			return nil, 0, fmt.Errorf("parquet: levels size mismatch (got %d, want %d)", len(out), wantLen)
		}
		return out, consumed, nil
	case pqCodecLz4:
		if len(src) < 4 {
			return nil, 0, fmt.Errorf("parquet: lz4 levels unit too short")
		}
		l := int(binary.LittleEndian.Uint32(src[:4]))
		if l != wantLen {
			return nil, 0, fmt.Errorf("parquet: lz4 levels size mismatch (prefix %d, want %d)", l, wantLen)
		}
		out, consumed, err := pqLz4BlockDecompressAt(src[4:], l)
		if err != nil {
			return nil, 0, err
		}
		return out, 4 + consumed, nil
	default:
		return nil, 0, fmt.Errorf("parquet: levels unit codec %s not supported in v2 pages", pqCodecName(codec))
	}
}

// pqSnappyDecompress decompresses a complete raw snappy block.
func pqSnappyDecompress(src []byte) ([]byte, error) {
	out, _, err := pqSnappyDecompressAt(src)
	return out, err
}

// pqSnappyDecompressAt decompresses one raw snappy block at the front of src,
// reporting the compressed bytes consumed. The block's own declared length
// bounds consumption, so a trailing compressed unit is left intact.
func pqSnappyDecompressAt(src []byte) ([]byte, int, error) {
	pos := 0
	total, err := lebU64(src, &pos)
	if err != nil {
		return nil, 0, err
	}
	out := make([]byte, 0, total)
	for len(out) < int(total) {
		if pos >= len(src) {
			return nil, 0, fmt.Errorf("snappy: truncated tag stream")
		}
		tag := src[pos]
		pos++
		var n, off int
		switch tag & 0x03 {
		case 0: // literal
			switch lc := int(tag >> 2); {
			case lc < 60:
				n = lc + 1
			case lc == 60:
				if pos >= len(src) {
					return nil, 0, fmt.Errorf("snappy: truncated length extension")
				}
				n = int(src[pos]) + 1
				pos++
			case lc == 61:
				if pos+2 > len(src) {
					return nil, 0, fmt.Errorf("snappy: truncated length extension")
				}
				n = int(binary.LittleEndian.Uint16(src[pos:])) + 1
				pos += 2
			case lc == 62:
				if pos+3 > len(src) {
					return nil, 0, fmt.Errorf("snappy: truncated length extension")
				}
				n = int(uint32(src[pos])|uint32(src[pos+1])<<8|uint32(src[pos+2])<<16) + 1
				pos += 3
			default:
				if pos+4 > len(src) {
					return nil, 0, fmt.Errorf("snappy: truncated length extension")
				}
				n = int(binary.LittleEndian.Uint32(src[pos:])) + 1
				pos += 4
			}
			if pos+n > len(src) {
				return nil, 0, fmt.Errorf("snappy: truncated literal")
			}
			out = append(out, src[pos:pos+n]...)
			pos += n
		case 1: // copy, 1-byte offset
			if pos >= len(src) {
				return nil, 0, fmt.Errorf("snappy: truncated copy offset")
			}
			n = 4 + int(tag>>2)&0x7
			off = int(uint32(tag)&0xe0<<3 | uint32(src[pos]))
			pos++
			if err := pqSnappyCopy(&out, off, n); err != nil {
				return nil, 0, err
			}
		case 2: // copy, 2-byte offset
			if pos+2 > len(src) {
				return nil, 0, fmt.Errorf("snappy: truncated copy offset")
			}
			n = 1 + int(tag>>2)
			off = int(binary.LittleEndian.Uint16(src[pos:]))
			pos += 2
			if err := pqSnappyCopy(&out, off, n); err != nil {
				return nil, 0, err
			}
		case 3: // copy, 4-byte offset
			if pos+4 > len(src) {
				return nil, 0, fmt.Errorf("snappy: truncated copy offset")
			}
			n = 1 + int(tag>>2)
			off = int(binary.LittleEndian.Uint32(src[pos:]))
			pos += 4
			if err := pqSnappyCopy(&out, off, n); err != nil {
				return nil, 0, err
			}
		}
	}
	if len(out) != int(total) {
		return nil, 0, fmt.Errorf("snappy: length mismatch")
	}
	return out, pos, nil
}

// pqSnappyCopy appends n bytes copied from n..offset bytes earlier in the
// output, expanding overlaps one byte at a time.
func pqSnappyCopy(out *[]byte, off, n int) error {
	if off <= 0 || off > len(*out) {
		return fmt.Errorf("snappy: bad copy offset %d (output so far %d)", off, len(*out))
	}
	for i := 0; i < n; i++ {
		*out = append(*out, (*out)[len(*out)-off])
	}
	return nil
}

// pqLz4BlockDecompress decompresses a complete LZ4 block.
func pqLz4BlockDecompress(src []byte, wantLen int) ([]byte, error) {
	out, _, err := pqLz4BlockDecompressAt(src, wantLen)
	return out, err
}

// pqLz4BlockDecompressAt decompresses LZ4 tokens at the front of src, stopping
// once wantLen output bytes have been produced, and reports the compressed
// bytes consumed.
func pqLz4BlockDecompressAt(src []byte, wantLen int) ([]byte, int, error) {
	pos := 0
	var out []byte
	for len(out) < wantLen {
		if pos >= len(src) {
			return nil, 0, fmt.Errorf("lz4: truncated stream")
		}
		token := src[pos]
		pos++
		litLen := int(token >> 4)
		if litLen == 15 {
			for {
				if pos >= len(src) {
					return nil, 0, fmt.Errorf("lz4: truncated literal length")
				}
				b := src[pos]
				pos++
				litLen += int(b)
				if b != 0xFF {
					break
				}
			}
		}
		if pos+litLen > len(src) {
			return nil, 0, fmt.Errorf("lz4: truncated literals")
		}
		out = append(out, src[pos:pos+litLen]...)
		pos += litLen
		if len(out) >= wantLen {
			break
		}
		matchLen := int(token&0x0F) + 4
		if token&0x0F == 15 {
			for {
				if pos >= len(src) {
					return nil, 0, fmt.Errorf("lz4: truncated match length")
				}
				b := src[pos]
				pos++
				matchLen += int(b)
				if b != 0xFF {
					break
				}
			}
		}
		if pos+2 > len(src) {
			return nil, 0, fmt.Errorf("lz4: truncated match offset")
		}
		off := int(binary.LittleEndian.Uint16(src[pos:]))
		pos += 2
		if off <= 0 || off > len(out) {
			return nil, 0, fmt.Errorf("lz4: bad match offset %d", off)
		}
		for i := 0; i < matchLen; i++ {
			out = append(out, out[len(out)-off])
		}
	}
	if len(out) != wantLen {
		return nil, 0, fmt.Errorf("lz4: length mismatch")
	}
	return out, pos, nil
}

// ---- value-level decoders -------------------------------------------------

// pqRleHybrid decodes the RLE/bit-packed hybrid stream used for definition
// levels and dictionary indices. bitWidth must be the width the stream was
// produced at.
func pqRleHybrid(src []byte, bitWidth int) ([]int64, error) {
	if bitWidth < 1 {
		return nil, fmt.Errorf("parquet: zero-bit-width hybrid stream")
	}
	valueBytes := (bitWidth + 7) / 8
	var out []int64
	pos := 0
	for pos < len(src) {
		h, err := lebU64(src, &pos)
		if err != nil {
			return nil, err
		}
		if h&1 == 0 { // RLE run
			count := int(h >> 1)
			if pos+valueBytes > len(src) {
				return nil, fmt.Errorf("parquet: truncated RLE run value")
			}
			var v int64
			for i := 0; i < valueBytes; i++ {
				v |= int64(src[pos+i]) << (8 * i)
			}
			pos += valueBytes
			for i := 0; i < count; i++ {
				out = append(out, v)
			}
		} else { // bit-packed run: complete groups of 8 values each
			count := int(h>>1) * 8
			need := (count*bitWidth + 7) / 8
			if pos+need > len(src) {
				return nil, fmt.Errorf("parquet: truncated bit-packed run")
			}
			if err := pqUnpackBits(src, &pos, count, bitWidth, &out); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// pqRleHybridBounded decodes a hybrid stream emitting at most cap values,
// truncating any run that crosses the cap. Writers pad run encodings to group
// boundaries, so a compliant stream can parse structurally to more values
// than it positions; consumers reconcile against the declared count by
// stopping at the cap, leaving the padding unconsumed.
func pqRleHybridBounded(src []byte, bitWidth, cap int) ([]int64, error) {
	if bitWidth < 1 {
		return nil, fmt.Errorf("parquet: zero-bit-width hybrid stream")
	}
	valueBytes := (bitWidth + 7) / 8
	var out []int64
	pos := 0
	for len(out) < cap {
		if pos >= len(src) {
			break
		}
		h, err := lebU64(src, &pos)
		if err != nil {
			return nil, err
		}
		if h&1 == 0 { // RLE run
			if pos+valueBytes > len(src) {
				return nil, fmt.Errorf("parquet: truncated RLE run value")
			}
			var v int64
			for i := 0; i < valueBytes; i++ {
				v |= int64(src[pos+i]) << (8 * i)
			}
			pos += valueBytes
			for i := 0; i < int(h>>1) && len(out) < cap; i++ {
				out = append(out, v)
			}
		} else { // bit-packed run
			count := int(h>>1) * 8
			need := (count*bitWidth + 7) / 8
			if pos+need > len(src) {
				return nil, fmt.Errorf("parquet: truncated bit-packed run")
			}
			want := count
			if want > cap-len(out) {
				want = cap - len(out)
			}
			if err := pqUnpackBits(src, &pos, want, bitWidth, &out); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// pqBitPacked decodes a legacy BIT_PACKED level stream.
func pqBitPacked(src []byte, count, bitWidth int) ([]int64, error) {
	if bitWidth < 1 {
		return nil, fmt.Errorf("parquet: zero-bit-width packed stream")
	}
	var out []int64
	pos := 0
	if err := pqUnpackBits(src, &pos, count, bitWidth, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// pqUnpackBits reads count values of bitWidth bits each, LSB-first across a
// continuous bit stream. *pos is a byte offset; on success it advances past
// the consumed bytes.
func pqUnpackBits(src []byte, pos *int, count, bitWidth int, out *[]int64) error {
	need := (count*bitWidth + 7) / 8
	if *pos+need > len(src) {
		return fmt.Errorf("parquet: truncated bit-packed run")
	}
	base := *pos
	bitPos := 0
	for i := 0; i < count; i++ {
		var v int64
		for b := 0; b < bitWidth; b++ {
			if src[base+bitPos/8]&(1<<uint(bitPos%8)) != 0 {
				v |= 1 << b
			}
			bitPos++
		}
		*out = append(*out, v)
	}
	*pos += need
	return nil
}

// pqPlainDecode decodes a run of PLAIN-encoded values of the given physical
// type. count bounds the value count when the caller knows it. isString marks
// byte payloads to be decoded as text.
func pqPlainDecode(physical int32, typeLength int32, isString bool, count int, src []byte) ([]any, error) {
	var out []any
	switch physical {
	case pqTypeBoolean:
		if count > 0 && len(src) == (count+7)/8 && len(src) != count {
			// Spec-compliant writers bit-pack boolean PLAIN values (one bit
			// each); a section sized to the bit-packed extent carries them.
			vals, err := pqBitPacked(src, count, 1)
			if err != nil {
				return nil, err
			}
			for _, v := range vals {
				out = append(out, v == 1)
			}
		} else {
			for _, b := range src {
				if b > 1 {
					return nil, fmt.Errorf("parquet: malformed boolean value %d", b)
				}
				out = append(out, b == 1)
			}
		}
	case pqTypeInt32:
		for pos := 0; pos < len(src); pos += 4 {
			if pos+4 > len(src) {
				return nil, fmt.Errorf("parquet: short int32 run")
			}
			out = append(out, int64(binary.LittleEndian.Uint32(src[pos:])))
		}
	case pqTypeInt64:
		for pos := 0; pos < len(src); pos += 8 {
			if pos+8 > len(src) {
				return nil, fmt.Errorf("parquet: short int64 run")
			}
			out = append(out, int64(binary.LittleEndian.Uint64(src[pos:])))
		}
	case pqTypeInt96:
		for pos := 0; pos < len(src); pos += 12 {
			if pos+12 > len(src) {
				return nil, fmt.Errorf("parquet: short int96 run")
			}
			if h := src[pos+8 : pos+12]; h[0]|h[1]|h[2]|h[3] != 0 {
				return nil, fmt.Errorf("parquet: int96 value out of int64 range")
			}
			out = append(out, int64(binary.LittleEndian.Uint64(src[pos:pos+8])))
		}
		if len(src)%12 != 0 {
			return nil, fmt.Errorf("parquet: short int96 run")
		}
	case pqTypeFloat:
		for pos := 0; pos < len(src); pos += 4 {
			if pos+4 > len(src) {
				return nil, fmt.Errorf("parquet: short float run")
			}
			out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(src[pos:])))
		}
	case pqTypeDouble:
		for pos := 0; pos < len(src); pos += 8 {
			if pos+8 > len(src) {
				return nil, fmt.Errorf("parquet: short double run")
			}
			out = append(out, math.Float64frombits(binary.LittleEndian.Uint64(src[pos:])))
		}
	case pqTypeByteArray:
		for pos := 0; pos < len(src); {
			if pos+4 > len(src) {
				return nil, fmt.Errorf("parquet: short byte-array length")
			}
			n := int(binary.LittleEndian.Uint32(src[pos:]))
			pos += 4
			if pos+n > len(src) {
				return nil, fmt.Errorf("parquet: short byte-array payload")
			}
			b := src[pos : pos+n]
			pos += n
			if isString {
				out = append(out, string(b))
			} else {
				out = append(out, append([]byte(nil), b...))
			}
		}
	case pqTypeFixedLenByte:
		n := int(typeLength)
		for pos := 0; pos < len(src); {
			if pos+n > len(src) {
				return nil, fmt.Errorf("parquet: short fixed-length payload")
			}
			b := src[pos : pos+n]
			pos += n
			if isString {
				out = append(out, string(b))
			} else {
				out = append(out, append([]byte(nil), b...))
			}
		}
	default:
		return nil, fmt.Errorf("parquet: unsupported physical type %d", physical)
	}
	return out, nil
}

// pqByteStreamSplit decodes BYTE_STREAM_SPLIT-encoded integers: the payload
// is the concatenation of one byte plane per value byte.
func pqByteStreamSplit(physical int32, src []byte) ([]any, error) {
	per := 0
	switch physical {
	case pqTypeInt32:
		per = 4
	case pqTypeInt64:
		per = 8
	default:
		return nil, fmt.Errorf("parquet: byte-stream-split unsupported for type %d", physical)
	}
	if per == 0 || len(src)%per != 0 {
		return nil, fmt.Errorf("parquet: byte-stream-split payload size %d not a multiple of %d", len(src), per)
	}
	n := len(src) / per
	out := make([]any, n)
	for i := 0; i < n; i++ {
		var v int64
		for b := 0; b < per; b++ {
			v |= int64(src[b*n+i]) << (8 * b)
		}
		out[i] = v
	}
	return out, nil
}

// ---- column and row assembly ----------------------------------------------

// pqLeaf is the flattened view of one schema leaf this reader can serve.
// name is the row-map key: the top-level column name for flat columns and
// flat list shapes, the full dotted path for flattened nesting. maxRep > 0
// marks a list-shaped column of depth maxRep; its decoded values are row-
// aligned entries (lists of element values, nil for null rows, empty slices
// for empty lists, nested lists for nested repetition).
type pqLeaf struct {
	name       string
	fullPath   []string // full schema path, root excluded
	physical   int32
	typeLength int32
	maxDef     int // maximum definition level
	maxRep     int // maximum repetition level
	isString   bool
	uintBits   int // >0 when the converted type marks a representable unsigned integer
}

// pqSubtree reports the preorder extent and the primitive-leaf count of the
// node rooted at els[i].
func pqSubtree(els []pqSchemaNode, i int) (int, int, error) {
	n := &els[i]
	if n.numChildren <= 0 {
		leaf := 0
		if n.physical != 0 {
			leaf = 1
		}
		return 1, leaf, nil
	}
	size, leaves := 1, 0
	j := i + 1
	for c := int32(0); c < n.numChildren; c++ {
		if j >= len(els) {
			return 0, 0, fmt.Errorf("parquet: schema element list truncated")
		}
		cs, cl, err := pqSubtree(els, j)
		if err != nil {
			return 0, 0, err
		}
		size += cs
		leaves += cl
		j += cs
	}
	return size, leaves, nil
}

// pqSchemaLeaves flattens the preorder schema element list into row-aligned
// leaves. Struct-typed nesting flattens into one leaf per primitive
// descendant; a repeated group spanning several descendants (a repeated
// struct) flattens into one list-shaped leaf per descendant; nested
// repetition flattens into deeper list shapes. The maximum
// definition/repetition levels follow the format's spec algorithm along each
// leaf's path. Flattening is lossless for required-struct nesting and for
// list shapes whose elements carry no intra-element structure; repeated-
// struct columns flatten into parallel list columns aligned by element
// index, which preserves every value while dropping the grouping between a
// struct's fields within one element.
func pqSchemaLeaves(els []pqSchemaNode) ([]pqLeaf, error) {
	if len(els) == 0 {
		return nil, fmt.Errorf("parquet: empty schema")
	}
	if els[0].numChildren <= 0 {
		return nil, fmt.Errorf("parquet: schema root declares no children")
	}
	size, _, err := pqSubtree(els, 0)
	if err != nil {
		return nil, err
	}
	if size != len(els) {
		return nil, fmt.Errorf("parquet: schema element list malformed")
	}
	var leaves []pqLeaf
	// walk descends one schema node. maxDef/maxRep accumulate the spec's
	// level maxima along the path; legacyList marks the interior of a
	// repeated group whose subtree spans a single primitive leaf directly
	// beneath it (the flat list shape).
	var walk func(i, maxDef, maxRep int, legacyList bool, path []string) (int, error)
	walk = func(i, maxDef, maxRep int, legacyList bool, path []string) (int, error) {
		n := &els[i]
		if n.numChildren <= 0 {
			if !n.hasType {
				return i, fmt.Errorf("parquet: malformed schema node %q", n.name)
			}
			switch n.repetition {
			case pqRepetitionOptional:
				maxDef++
			case pqRepetitionRepeated:
				// A repeated primitive is a list of width one.
				maxDef += 2
				maxRep++
			}
			full := append(append([]string(nil), path...), n.name)
			key := strings.Join(full, ".")
			// legacyList marks a leaf directly beneath a single-leaf repeated
			// group: the flat list shape. Whichever annotation carries the
			// repetition (the field itself or an intermediate node), such a
			// list lives under one top-level field, so it keeps that field's
			// row key.
			if legacyList && len(path) <= 2 {
				key = path[0]
			}
			leaves = append(leaves, pqLeaf{
				name:       key,
				fullPath:   full,
				physical:   n.physical,
				typeLength: n.typeLength,
				maxDef:     maxDef,
				maxRep:     maxRep,
				isString:   n.converted == pqConvertedUTF8 || n.logicalVar == pqLogicalString,
				uintBits:   pqUintBits(n.converted),
			})
			return i + 1, nil
		}
		_, subLeaves, err := pqSubtree(els, i)
		if err != nil {
			return i, err
		}
		legacy := n.repetition == pqRepetitionRepeated && subLeaves == 1
		cDef, cRep := maxDef, maxRep
		switch n.repetition {
		case pqRepetitionOptional:
			cDef++
		case pqRepetitionRepeated:
			cDef++
			cRep++
		}
		path = append(append([]string(nil), path...), n.name)
		j := i + 1
		for c := int32(0); c < n.numChildren; c++ {
			j, err = walk(j, cDef, cRep, legacy, path)
			if err != nil {
				return i, err
			}
		}
		return j, nil
	}
	j := 1
	for c := int32(0); c < els[0].numChildren; c++ {
		j, err = walk(j, 0, 0, false, nil)
		if err != nil {
			return nil, err
		}
	}
	if len(leaves) == 0 {
		return nil, fmt.Errorf("parquet: schema root declares no children")
	}
	return leaves, nil
}

func pqUintBits(converted int32) int {
	switch converted {
	case pqConvertedU8:
		return 8
	case pqConvertedU16:
		return 16
	case pqConvertedU32:
		return 32
	default:
		// UINT_64 values stay two's-complement int64; nothing to reinterpret.
		return 0
	}
}

// pqConvert applies logical-type reinterpretation to one decoded value.
func pqConvert(leaf pqLeaf, v any) any {
	if i, ok := v.(int64); ok && leaf.uintBits > 0 && i < 0 {
		return i + int64(1)<<uint(leaf.uintBits)
	}
	return v
}

// pqDecodeColumnChunk decodes one column chunk into its value column (nil
// entries mark nulls; list-shaped columns decode to one entry per row).
func pqDecodeColumnChunk(data []byte, chunk pqColumnChunk, leaf pqLeaf) ([]any, error) {
	name := leaf.name
	if chunk.meta.physical != leaf.physical {
		return nil, fmt.Errorf("parquet: column %q physical type mismatch", name)
	}
	if !pqSamePath(chunk.meta.pathInSchema, leaf.fullPath) {
		return nil, fmt.Errorf("parquet: column %q path %v does not match schema", name, chunk.meta.pathInSchema)
	}

	meta := chunk.meta
	if meta.totalCompressedSize <= 0 {
		return nil, fmt.Errorf("parquet: column %q chunk carries no compressed size", name)
	}
	// The dictionary page, when present, leads the chunk; otherwise the first
	// data page does.
	start := meta.dictPageOffset
	if start <= 0 {
		start = meta.dataPageOffset
	}
	if start <= 0 {
		return nil, fmt.Errorf("parquet: column %q chunk carries no usable offset", name)
	}
	if start+meta.totalCompressedSize > int64(len(data)) {
		return nil, fmt.Errorf("parquet: column %q chunk offsets out of bounds", name)
	}

	codec := meta.codec
	pos := int(start)
	total := int(meta.totalCompressedSize)
	var dictionary []any
	var col []any

	for {
		consumed := pos - int(start)
		if consumed >= total {
			break
		}
		t := &pqThrift{data: data, pos: pos}
		hdr, hdrSize, err := parsePQPageHeader(t)
		if err != nil {
			return nil, fmt.Errorf("parquet: column %q: %w", name, err)
		}
		if pos+hdrSize+int(hdr.compressed) > len(data) {
			return nil, fmt.Errorf("parquet: column %q: page overruns file", name)
		}
		src := data[pos+hdrSize : pos+hdrSize+int(hdr.compressed)]
		switch hdr.pageType {
		case pqPageDictionary:
			if dictionary != nil {
				return nil, fmt.Errorf("parquet: column %q: repeated dictionary page", name)
			}
			page, err := pqDecompress(codec, src, int(hdr.uncompressed))
			if err != nil {
				return nil, fmt.Errorf("parquet: column %q: %w", name, err)
			}
			values, err := pqPlainDecode(leaf.physical, leaf.typeLength, leaf.isString, int(hdr.dictionary.numValues), page)
			if err != nil {
				return nil, fmt.Errorf("parquet: column %q: %w", name, err)
			}
			if hdr.dictionary != nil && hdr.dictionary.numValues > 0 && int(hdr.dictionary.numValues) != len(values) {
				return nil, fmt.Errorf("parquet: column %q: dictionary size mismatch", name)
			}
			for _, v := range values {
				dictionary = append(dictionary, pqConvert(leaf, v))
			}
		case pqPageData:
			if hdr.dataV1 == nil {
				return nil, fmt.Errorf("parquet: column %q: data page missing header", name)
			}
			page, err := pqDecompress(codec, src, int(hdr.uncompressed))
			if err != nil {
				return nil, fmt.Errorf("parquet: column %q: %w", name, err)
			}
			vals, err := pqDecodeDataPageV1(leaf, page, hdr.dataV1, dictionary)
			if err != nil {
				return nil, fmt.Errorf("parquet: column %q: %w", name, err)
			}
			col = append(col, vals...)
		case pqPageDataV2:
			if hdr.dataV2 == nil {
				return nil, fmt.Errorf("parquet: column %q: v2 page missing header", name)
			}
			vals, err := pqDecodeDataPageV2(leaf, src, int(hdr.compressed), codec, hdr.dataV2, dictionary)
			if err != nil {
				return nil, fmt.Errorf("parquet: column %q: %w", name, err)
			}
			col = append(col, vals...)
		case pqPageIndex:
			// Index pages carry page-level metadata only; the data is unused.
		default:
			return nil, fmt.Errorf("parquet: column %q: unsupported page type %d", name, hdr.pageType)
		}
		pos += hdrSize + int(hdr.compressed)
	}
	if pos-int(start) != total {
		return nil, fmt.Errorf("parquet: column %q: chunk size mismatch", name)
	}
	// Flat columns decode one value per row, so the chunk's declared position
	// count must equal the decoded length. List columns decode to rows while
	// the declared count is element positions; their positions were already
	// reconciled page by page, and the row-aligned output is bounded by the
	// row-group cross-column length equality and the footer row count.
	if leaf.maxRep == 0 && int64(len(col)) != meta.numValues {
		return nil, fmt.Errorf("parquet: column %q: decoded %d values, chunk declares %d", name, len(col), meta.numValues)
	}
	return col, nil
}

// pqSamePath reports two schema paths for equality.
func pqSamePath(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// pqDecodeLevelSection decodes one level section under its declared
// encoding, validating that it reconciles to exactly numValues levels within
// [0, maxLevel]. Hybrid streams are consumed only up to the declared count,
// because writers pad run encodings to group boundaries and a compliant
// stream therefore parses structurally to more values than it positions; a
// BIT_PACKED declaration is read hybrid-first, with genuine packed bits as
// the fallback, since writers vary in what they actually emit, and the range
// check is what keeps a wrong-width or wrong-role reading from reconciling.
func pqDecodeLevelSection(declared int32, src []byte, numValues, maxLevel int) ([]int64, error) {
	width := pqLevelWidth(maxLevel)
	var (
		lv  []int64
		err error
	)
	switch declared {
	case pqEncodingBitPacked:
		if v, herr := pqRleHybridBounded(src, width, numValues); herr == nil && len(v) == numValues {
			lv = v
		} else {
			lv, err = pqBitPacked(src, numValues, width)
		}
	case pqEncodingRle:
		lv, err = pqRleHybridBounded(src, width, numValues)
	default:
		return nil, fmt.Errorf("unsupported level encoding %d", declared)
	}
	if err != nil {
		return nil, err
	}
	if len(lv) != numValues {
		return nil, fmt.Errorf("level count %d != declared %d", len(lv), numValues)
	}
	for _, v := range lv {
		if v < 0 || v > int64(maxLevel) {
			return nil, fmt.Errorf("level value %d outside [0, %d]", v, maxLevel)
		}
	}
	return lv, nil
}

// pqDecodeDataPageV1 decodes a v1 data page: optional length-prefixed level
// section(s) followed by the value section, with rows reassembled from the
// levels. List-shaped columns carry two level sections whose ordering
// varies by writer; both role assignments are reproduced and the one that
// reconciles is accepted.
func pqDecodeDataPageV1(leaf pqLeaf, page []byte, hdr *pqDataPageHeader, dictionary []any) ([]any, error) {
	buf := page
	numValues := int(hdr.numValues)
	var defLevels, repLevels []int64
	if leaf.maxDef > 0 || leaf.maxRep > 0 {
		if len(buf) < 4 {
			return nil, fmt.Errorf("v1 page: missing level-section length")
		}
		n1 := int(binary.LittleEndian.Uint32(buf[:4]))
		buf = buf[4:]
		if len(buf) < n1 {
			return nil, fmt.Errorf("v1 page: first level section overruns page")
		}
		sec1 := buf[:n1]
		buf = buf[n1:]
		if leaf.maxRep > 0 {
			if len(buf) < 4 {
				return nil, fmt.Errorf("v1 page: missing second level-section length")
			}
			n2 := int(binary.LittleEndian.Uint32(buf[:4]))
			buf = buf[4:]
			if len(buf) < n2 {
				return nil, fmt.Errorf("v1 page: second level section overruns page")
			}
			sec2 := buf[:n2]
			buf = buf[n2:]
			// candidate decodes the sections under one role assignment; both
			// sections must reconcile. The repetition-first assignment is
			// tried first: it is the ordering the observed writers (Arrow/
			// parquet-cpp) emit, and it also wins the degenerate tie where
			// both assignments reconcile (marker-only pages), where the
			// definition-first reading would be uninterpretable.
			candidate := func(encFirst int32, maxFirst int, encSecond int32, maxSecond int) (defL, repL []int64, err error) {
				first, ferr := pqDecodeLevelSection(encFirst, sec1, numValues, maxFirst)
				if ferr != nil {
					return nil, nil, ferr
				}
				second, serr := pqDecodeLevelSection(encSecond, sec2, numValues, maxSecond)
				if serr != nil {
					return nil, nil, serr
				}
				if maxFirst == leaf.maxRep {
					return second, first, nil
				}
				return first, second, nil
			}
			var candErr error
			defLevels, repLevels, candErr = candidate(hdr.repLevelEnc, leaf.maxRep, hdr.defLevelEnc, leaf.maxDef)
			if candErr != nil {
				var altErr error
				defLevels, repLevels, altErr = candidate(hdr.defLevelEnc, leaf.maxDef, hdr.repLevelEnc, leaf.maxRep)
				if altErr != nil {
					return nil, fmt.Errorf("v1 page: level sections reconcile under neither ordering (repetition-first: %v; definition-first: %v)", candErr, altErr)
				}
			}
		} else {
			var err error
			defLevels, err = pqDecodeLevelSection(hdr.defLevelEnc, sec1, numValues, leaf.maxDef)
			if err != nil {
				return nil, fmt.Errorf("v1 page: definition levels: %w", err)
			}
		}
	}

	values, err := pqDecodeValueSection(leaf, buf, hdr.encoding, dictionary, pqPresentCount(leaf, numValues, defLevels))
	if err != nil {
		return nil, err
	}
	values = pqTruncateToPresent(leaf, numValues, defLevels, values)
	return pqAssembleRows(leaf, numValues, defLevels, repLevels, values)
}

// pqDecodeDataPageV2 decodes a v2 data page. Levels and values are compressed
// separately inside the page payload; a level unit's compressed extent is
// recovered from its codec's self-delimiting representation, sized against
// the header, and the values unit is the remainder of the payload. Levels are
// RLE-encoded by the format for v2 pages. List-shaped columns carry two
// level units whose ordering varies by writer; both role assignments are
// reproduced and the one that reconciles is accepted.
func pqDecodeDataPageV2(leaf pqLeaf, src []byte, compSize int, codec int32, hdr *pqDataPageHeaderV2, dictionary []any) ([]any, error) {
	numValues := int(hdr.numValues)
	effCodec := codec
	if hdr.hasCompressed && !hdr.isCompressed {
		effCodec = pqCodecUncompressed
	}

	var defLevels, repLevels []int64
	pos := 0
	if leaf.maxDef > 0 || leaf.maxRep > 0 {
		if leaf.maxRep > 0 {
			// candidate decodes the two level units under one role
			// assignment, each sized and range-checked against its role.
			// The repetition-first assignment is tried first: it is the
			// ordering the observed writers (Arrow/parquet-cpp) emit, and
			// it also wins the degenerate tie where both assignments
			// reconcile (marker-only pages), where the definition-first
			// reading would be uninterpretable.
			candidate := func(sizeFirst, maxFirst, sizeSecond, maxSecond int) (consumed int, defL, repL []int64, err error) {
				blob1, c1, derr := pqLevelsUnitDecompress(effCodec, src, sizeFirst)
				if derr != nil {
					return 0, nil, nil, derr
				}
				l1, derr := pqDecodeLevelSection(pqEncodingRle, blob1, numValues, maxFirst)
				if derr != nil {
					return 0, nil, nil, derr
				}
				blob2, c2, derr := pqLevelsUnitDecompress(effCodec, src[c1:], sizeSecond)
				if derr != nil {
					return 0, nil, nil, derr
				}
				l2, derr := pqDecodeLevelSection(pqEncodingRle, blob2, numValues, maxSecond)
				if derr != nil {
					return 0, nil, nil, derr
				}
				if maxFirst == leaf.maxRep {
					return c1 + c2, l2, l1, nil
				}
				return c1 + c2, l1, l2, nil
			}
			var candErr error
			pos, defLevels, repLevels, candErr = candidate(int(hdr.repLevelsSize), leaf.maxRep, int(hdr.defLevelsSize), leaf.maxDef)
			if candErr != nil {
				var altErr error
				pos, defLevels, repLevels, altErr = candidate(int(hdr.defLevelsSize), leaf.maxDef, int(hdr.repLevelsSize), leaf.maxRep)
				if altErr != nil {
					return nil, fmt.Errorf("v2 page: level units reconcile under neither ordering (repetition-first: %v; definition-first: %v)", candErr, altErr)
				}
			}
		} else if int(hdr.defLevelsSize) > 0 {
			blob, consumed, err := pqLevelsUnitDecompress(effCodec, src, int(hdr.defLevelsSize))
			if err != nil {
				return nil, err
			}
			defLevels, err = pqDecodeLevelSection(pqEncodingRle, blob, numValues, leaf.maxDef)
			if err != nil {
				return nil, fmt.Errorf("v2 page: definition levels: %w", err)
			}
			pos += consumed
		}
	}

	present := pqPresentCount(leaf, numValues, defLevels)
	// The present/null cross-check is unambiguous for flat columns; list-
	// shaped columns' markers vary by writer in how they are accounted for,
	// so the check is deferred to the position reconciliation already
	// applied to each level unit.
	if leaf.maxRep == 0 && int32(present)+hdr.numNulls != hdr.numValues {
		return nil, fmt.Errorf("v2 page: present/null split inconsistent (%d present + %d nulls vs %d values)", present, hdr.numNulls, hdr.numValues)
	}

	valuesCompSize := compSize - pos
	if valuesCompSize < 0 {
		return nil, fmt.Errorf("v2 page: levels overrun page payload")
	}
	var values []any
	if valuesCompSize > 0 {
		want := -1
		if per, ok := pqFixedValueLen(leaf.physical); ok {
			want = present * per
		}
		page, err := pqDecompress(effCodec, src[pos:], want)
		if err != nil {
			return nil, err
		}
		values, err = pqDecodeValueSection(leaf, page, hdr.encoding, dictionary, present)
		if err != nil {
			return nil, err
		}
	}
	values = pqTruncateToPresent(leaf, numValues, defLevels, values)
	if present != len(values) {
		return nil, fmt.Errorf("v2 page: value count %d does not match present-value count %d", len(values), present)
	}
	return pqAssembleRows(leaf, numValues, defLevels, repLevels, values)
}

// pqPresentCount counts the positions whose definition level reaches the
// maximum, i.e. the positions that carry present values.
func pqPresentCount(leaf pqLeaf, numValues int, defLevels []int64) int {
	if leaf.maxDef == 0 {
		return numValues
	}
	present := 0
	for _, lv := range defLevels {
		if int(lv) == leaf.maxDef {
			present++
		}
	}
	return present
}

// pqTruncateToPresent drops dictionary indices past the present-value count.
// Writers pad index streams to group boundaries, so the stream can carry more
// indices than present values; the surplus is trailing padding. A shortfall is
// left intact for the downstream count check to report.
func pqTruncateToPresent(leaf pqLeaf, numValues int, defLevels []int64, values []any) []any {
	present := numValues
	if leaf.maxDef > 0 {
		present = 0
		for _, lv := range defLevels {
			if int(lv) == leaf.maxDef {
				present++
			}
		}
	}
	if len(values) > present {
		return values[:present]
	}
	return values
}

// pqFlatRows restores nulls from definition levels for a flat column,
// consuming one value per present slot. It returns nil when the counts do not
// reconcile.
func pqFlatRows(leaf pqLeaf, numValues int, defLevels []int64, values []any) []any {
	if leaf.maxDef == 0 {
		if len(values) != numValues {
			return nil
		}
		return values
	}
	present := 0
	for _, lv := range defLevels {
		if int(lv) == leaf.maxDef {
			present++
		}
	}
	if present != len(values) {
		return nil
	}
	out := make([]any, numValues)
	vi := 0
	for i := 0; i < numValues; i++ {
		if int(defLevels[i]) != leaf.maxDef {
			continue
		}
		out[i] = values[vi]
		vi++
	}
	return out
}

// pqAssembleRows folds the decoded levels and present values into row-aligned
// entries. Flat columns (maxRep == 0) restore nulls from the definition
// levels. List columns walk the positions in lockstep with the value stream:
// a repetition-0 position opens a row — a marker (definition below maximum)
// yields a null row for definition 0 and an empty list otherwise — and a
// repetition-1 position continues the open row with its value. Anything else
// fails explicitly.
func pqAssembleRows(leaf pqLeaf, numValues int, defLevels, repLevels []int64, values []any) ([]any, error) {
	if leaf.maxRep > 2 {
		return nil, fmt.Errorf("repetition depth %d unsupported", leaf.maxRep)
	}
	if leaf.maxRep == 2 {
		return pqNestedRows(leaf, numValues, defLevels, repLevels, values)
	}
	if leaf.maxRep == 0 {
		out := pqFlatRows(leaf, numValues, defLevels, values)
		if out == nil {
			return nil, fmt.Errorf("value count %d does not match present-value count", len(values))
		}
		return out, nil
	}
	maxDef := leaf.maxDef
	rows := make([]any, 0, numValues)
	var (
		current []any
		inRow   bool
		vi      int
	)
	for i := 0; i < numValues; i++ {
		def, rep := int(defLevels[i]), int(repLevels[i])
		switch {
		case rep > 1:
			return nil, fmt.Errorf("position %d: repetition level %d unsupported", i, rep)
		case rep == 0:
			if inRow {
				rows = append(rows, current)
				current, inRow = nil, false
			}
			if def < maxDef {
				if def == 0 {
					rows = append(rows, nil)
				} else {
					rows = append(rows, []any{})
				}
				continue
			}
			if vi >= len(values) {
				return nil, fmt.Errorf("position %d: value shortage", i)
			}
			current, inRow = []any{values[vi]}, true
			vi++
		default:
			if !inRow {
				return nil, fmt.Errorf("position %d: repetition continuation outside a row", i)
			}
			if def != maxDef {
				return nil, fmt.Errorf("position %d: null element unsupported", i)
			}
			if vi >= len(values) {
				return nil, fmt.Errorf("position %d: value shortage", i)
			}
			current = append(current, values[vi])
			vi++
		}
	}
	if inRow {
		rows = append(rows, current)
	}
	if vi != len(values) {
		return nil, fmt.Errorf("consumed %d of %d present values", vi, len(values))
	}
	return rows, nil
}

// pqNestedRows reassembles rows for a repeated shape of nesting depth two:
// the outermost repetition bounds rows, the next level bounds the row's
// struct elements, and the innermost continues an element's list. Definition
// levels classify each position: the maximum carries a value, one below marks
// a null element of the inner list, two below marks an empty inner list, and
// lower values mark struct absence, which reads nil for the flattened field.
func pqNestedRows(leaf pqLeaf, numValues int, defLevels, repLevels []int64, values []any) ([]any, error) {
	maxDef := leaf.maxDef
	rows := make([]any, 0, numValues)
	var (
		current []any // struct elements of the open row
		inRow   bool
		vi      int
	)
	closeRow := func() {
		if inRow {
			rows = append(rows, current)
		}
		current, inRow = nil, false
	}
	firstElement := func(def int, i int) ([]any, error) {
		switch {
		case def < maxDef-2:
			return []any{nil}, nil
		case def == maxDef-2:
			return []any{[]any{}}, nil
		case def == maxDef-1:
			return []any{[]any{nil}}, nil
		default:
			if vi >= len(values) {
				return nil, fmt.Errorf("position %d: value shortage", i)
			}
			vi++
			return []any{[]any{values[vi-1]}}, nil
		}
	}
	innerEntry := func(def int, i int) (any, error) {
		switch {
		case def == maxDef:
			if vi >= len(values) {
				return nil, fmt.Errorf("position %d: value shortage", i)
			}
			vi++
			return values[vi-1], nil
		case def == maxDef-1:
			return nil, nil
		default:
			return nil, fmt.Errorf("position %d: unsupported definition level %d", i, def)
		}
	}
	for i := 0; i < numValues; i++ {
		def, rep := int(defLevels[i]), int(repLevels[i])
		switch {
		case rep > 2:
			return nil, fmt.Errorf("position %d: repetition level %d unsupported", i, rep)
		case rep == 0 || (rep == 1 && def <= 1):
			closeRow()
			if def <= 1 {
				rows = append(rows, nil)
			} else {
				el, err := firstElement(def, i)
				if err != nil {
					return nil, err
				}
				current = []any{el}
				inRow = true
			}
		case rep == 1:
			if !inRow {
				return nil, fmt.Errorf("position %d: repetition continuation outside a row", i)
			}
			// Every struct element carries the same wrapped shape, whatever its
			// definition level marks; the continuation below addresses the
			// element's inner list by that shape.
			el, err := firstElement(def, i)
			if err != nil {
				return nil, err
			}
			current = append(current, el)
		case rep == 2:
			if !inRow || len(current) == 0 {
				return nil, fmt.Errorf("position %d: inner continuation outside a row", i)
			}
			last := current[len(current)-1]
			wrapper, ok := last.([]any)
			if !ok || len(wrapper) != 1 {
				return nil, fmt.Errorf("position %d: inner continuation outside a list element", i)
			}
			inner, isList := wrapper[0].([]any)
			if !isList || inner == nil {
				return nil, fmt.Errorf("position %d: inner continuation into a null element", i)
			}
			v, err := innerEntry(def, i)
			if err != nil {
				return nil, err
			}
			wrapper[0] = append(inner, v)
		}
	}
	closeRow()
	if vi != len(values) {
		return nil, fmt.Errorf("consumed %d of %d present values", vi, len(values))
	}
	return rows, nil
}

func pqLevelWidth(maxLevel int) int {
	w := bits.Len(uint(maxLevel))
	if w < 1 {
		w = 1
	}
	return w
}

// pqFixedValueLen reports the fixed byte width of one decoded value, when the
// physical type admits one.
func pqFixedValueLen(physical int32) (int, bool) {
	switch physical {
	case pqTypeBoolean:
		return 1, true
	case pqTypeInt32, pqTypeFloat:
		return 4, true
	case pqTypeInt64, pqTypeDouble:
		return 8, true
	case pqTypeInt96:
		return 12, true
	}
	return 0, false
}

// pqDecodeValueSection decodes the value section of a data page.
func pqDecodeValueSection(leaf pqLeaf, src []byte, encoding int32, dictionary []any, presentCount int) ([]any, error) {
	switch encoding {
	case pqEncodingRleDict:
		if len(src) == 0 {
			return nil, nil
		}
		if src[0] == 0 {
			// A zero-bit-width index stream marks a page whose positions are
			// all absent; it must not reconcile when present values exist.
			if presentCount != 0 {
				return nil, fmt.Errorf("parquet: zero-bit-width dictionary index stream with %d present values", presentCount)
			}
			return nil, nil
		}
		idx, err := pqRleHybrid(src[1:], int(src[0]))
		if err != nil {
			return nil, err
		}
		return pqMapIndices(leaf, dictionary, idx)
	case pqEncodingPlainDict:
		var idx []int64
		pos := 0
		for pos < len(src) {
			u, err := lebU64(src, &pos)
			if err != nil {
				return nil, err
			}
			idx = append(idx, int64(u))
		}
		return pqMapIndices(leaf, dictionary, idx)
	case pqEncodingPlain:
		values, err := pqPlainDecode(leaf.physical, leaf.typeLength, leaf.isString, presentCount, src)
		if err != nil {
			return nil, err
		}
		for i, v := range values {
			values[i] = pqConvert(leaf, v)
		}
		return values, nil
	case pqEncodingByteStreamSplit:
		values, err := pqByteStreamSplit(leaf.physical, src)
		if err != nil {
			return nil, err
		}
		for i, v := range values {
			values[i] = pqConvert(leaf, v)
		}
		return values, nil
	default:
		return nil, fmt.Errorf("parquet: unsupported value encoding %d", encoding)
	}
}

func pqMapIndices(leaf pqLeaf, dictionary []any, idx []int64) ([]any, error) {
	if dictionary == nil {
		return nil, fmt.Errorf("parquet: dictionary-encoded values without a dictionary page")
	}
	out := make([]any, len(idx))
	for i, v := range idx {
		if v < 0 || int(v) >= len(dictionary) {
			return nil, fmt.Errorf("parquet: dictionary index %d out of range %d", v, len(dictionary))
		}
		out[i] = dictionary[int(v)]
	}
	return out, nil
}

// ---- top-level entry -------------------------------------------------------

// loadParquet decodes a parquet export into generic records.
func loadParquet(raw []byte) ([]map[string]any, error) {
	meta, err := pqReadFooter(raw)
	if err != nil {
		return nil, err
	}
	leaves, err := pqSchemaLeaves(meta.schema)
	if err != nil {
		return nil, fmt.Errorf("parquet: %w", err)
	}

	var rows []map[string]any
	for gi, group := range meta.rowGroups {
		if len(group.columns) != len(leaves) {
			return nil, fmt.Errorf("parquet: row group %d declares %d columns, schema has %d", gi, len(group.columns), len(leaves))
		}
		decoded := make([][]any, len(leaves))
		for ci, chunk := range group.columns {
			vals, err := pqDecodeColumnChunk(raw, chunk, leaves[ci])
			if err != nil {
				return nil, err
			}
			decoded[ci] = vals
		}
		n := 0
		if len(decoded) > 0 {
			n = len(decoded[0])
			for ci, vals := range decoded {
				if len(vals) != n {
					return nil, fmt.Errorf("parquet: row group %d column %d length %d != %d", gi, ci, len(vals), n)
				}
			}
		}
		for r := 0; r < n; r++ {
			row := make(map[string]any, len(leaves))
			for ci, leaf := range leaves {
				row[leaf.name] = decoded[ci][r]
			}
			rows = append(rows, row)
		}
	}
	if int64(len(rows)) != meta.numRows {
		return nil, fmt.Errorf("parquet: decoded %d rows, footer declares %d", len(rows), meta.numRows)
	}
	return rows, nil
}

// pqReadFooter locates and parses the file footer.
func pqReadFooter(raw []byte) (*pqFileMeta, error) {
	if len(raw) < 8 || !bytes.HasSuffix(raw, []byte("PAR1")) {
		return nil, fmt.Errorf("parquet: missing trailing magic")
	}
	footLen := int(binary.LittleEndian.Uint32(raw[len(raw)-8 : len(raw)-4]))
	if footLen <= 0 || footLen > len(raw)-8 {
		return nil, fmt.Errorf("parquet: implausible footer length %d", footLen)
	}
	foot := raw[len(raw)-8-footLen : len(raw)-8]
	t := &pqThrift{data: foot}
	meta, err := parsePQFileMeta(t)
	if err != nil {
		return nil, fmt.Errorf("parquet: footer: %w", err)
	}
	if !t.eof() {
		return nil, fmt.Errorf("parquet: footer leaves trailing bytes")
	}
	return meta, nil
}
