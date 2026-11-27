// matdaemon-go: the Go compute core for MatDaemon's "go" backend.
//
// Author: Auro
//
// A persistent subprocess speaking JSON lines over stdin/stdout. One
// request per line, one response per line. Matrix payloads travel as
// base64 of the raw little-endian buffer, so float32/float64 values
// cross the boundary bit-exactly.
//
// Protocol:
//
//	request:  {"id":1,"op":"matmul","dtype":"float64",
//	           "a_shape":[m,k],"b_shape":[k,n],"a_b64":"...","b_b64":"..."}
//	response: {"id":1,"dtype":"float64","shape":[m,n],"data_b64":"..."}
//	failure:  {"id":1,"error":"..."}
//
// Numerics (the parity contract with the NumPy reference backend):
// per output element, MACs accumulate in strictly ascending k order
// with one rounding per MAC. float64 accumulates with math.FMA in
// float64. float32 inputs widen exactly to float64, accumulate with
// FMA in float64, and round once to binary32 on store. NaN/Inf follow
// IEEE-754 (inf*0 -> NaN, NaN poisons its dot product); subnormals
// are preserved, never flushed. Parallelism is over output rows
// only, so every element's accumulation order is fixed and the
// output is bit-deterministic run to run.
package main

import (
	"bufio"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
)

type request struct {
	ID     int64  `json:"id"`
	Op     string `json:"op"`
	Dtype  string `json:"dtype"`
	AShape [2]int `json:"a_shape"`
	BShape [2]int `json:"b_shape"`
	AB64   string `json:"a_b64"`
	BB64   string `json:"b_b64"`
}

type response struct {
	ID int64  `json:"id"`
	Dtype string `json:"dtype,omitempty"`
	Shape [2]int `json:"shape,omitempty"`
	// No omitempty on DataB64: a zero-size result legitimately
	// encodes to "" and the field must still be present.
	DataB64 string `json:"data_b64"`
	Error   string `json:"error,omitempty"`
}

func decodeF64(b64 string, count int) ([]float64, error) {
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, fmt.Errorf("base64 decode: %w", err)
	}
	if len(raw) != count*8 {
		return nil, fmt.Errorf("payload size %d, want %d values of float64", len(raw), count)
	}
	out := make([]float64, count)
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return out, nil
}

func decodeF32AsF64(b64 string, count int) ([]float64, error) {
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, fmt.Errorf("base64 decode: %w", err)
	}
	if len(raw) != count*4 {
		return nil, fmt.Errorf("payload size %d, want %d values of float32", len(raw), count)
	}
	out := make([]float64, count)
	for i := range out {
		out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
	}
	return out, nil
}

func encodeF64(vals []float64) string {
	raw := make([]byte, len(vals)*8)
	for i, v := range vals {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
	}
	return base64.StdEncoding.EncodeToString(raw)
}

func encodeF32FromF64(vals []float64) string {
	raw := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(v)))
	}
	return base64.StdEncoding.EncodeToString(raw)
}

// matmulF64 computes C = A*B with A (m x k), B (k x n), all row-major,
// accumulating each element in ascending k order with FMA. Rows are
// split across workers; each element is owned by exactly one worker,
// so the result is deterministic regardless of scheduling.
func matmulF64(a, b []float64, m, k, n int) []float64 {
	c := make([]float64, m*n)
	if m == 0 || n == 0 || k == 0 {
		return c
	}
	workers := runtime.NumCPU()
	if workers > m {
		workers = m
	}
	if workers < 1 {
		workers = 1
	}
	chunk := (m + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		i0 := w * chunk
		i1 := i0 + chunk
		if i0 >= m {
			break
		}
		if i1 > m {
			i1 = m
		}
		wg.Add(1)
		go func(i0, i1 int) {
			defer wg.Done()
			for i := i0; i < i1; i++ {
				row := c[i*n : (i+1)*n]
				aRow := a[i*k : (i+1)*k]
				for kk := 0; kk < k; kk++ {
					aik := aRow[kk]
					bRow := b[kk*n : (kk+1)*n]
					for j := 0; j < n; j++ {
						row[j] = math.FMA(aik, bRow[j], row[j])
					}
				}
			}
		}(i0, i1)
	}
	wg.Wait()
	return c
}

func handle(req request) response {
	if req.Op == "shutdown" {
		os.Exit(0)
	}
	if req.Op != "matmul" {
		return response{ID: req.ID, Error: fmt.Sprintf("unsupported op %q", req.Op)}
	}
	m, k := req.AShape[0], req.AShape[1]
	k2, n := req.BShape[0], req.BShape[1]
	if k != k2 {
		return response{ID: req.ID, Error: fmt.Sprintf("dimension mismatch: A is %dx%d, B is %dx%d", m, k, k2, n)}
	}
	if m < 0 || k < 0 || n < 0 {
		return response{ID: req.ID, Error: "negative dimensions"}
	}
	switch req.Dtype {
	case "float64":
		a, err := decodeF64(req.AB64, m*k)
		if err != nil {
			return response{ID: req.ID, Error: err.Error()}
		}
		b, err := decodeF64(req.BB64, k*n)
		if err != nil {
			return response{ID: req.ID, Error: err.Error()}
		}
		c := matmulF64(a, b, m, k, n)
		return response{ID: req.ID, Dtype: "float64", Shape: [2]int{m, n}, DataB64: encodeF64(c)}
	case "float32":
		// Widen exactly to float64, accumulate there, round once on store.
		a, err := decodeF32AsF64(req.AB64, m*k)
		if err != nil {
			return response{ID: req.ID, Error: err.Error()}
		}
		b, err := decodeF32AsF64(req.BB64, k*n)
		if err != nil {
			return response{ID: req.ID, Error: err.Error()}
		}
		c := matmulF64(a, b, m, k, n)
		return response{ID: req.ID, Dtype: "float32", Shape: [2]int{m, n}, DataB64: encodeF32FromF64(c)}
	default:
		return response{ID: req.ID, Error: fmt.Sprintf("unsupported dtype %q (want float32 or float64)", req.Dtype)}
	}
}

func main() {
	reader := bufio.NewReaderSize(os.Stdin, 1<<20)
	writer := bufio.NewWriterSize(os.Stdout, 1<<20)
	defer writer.Flush()
	for {
		line, err := reader.ReadBytes('\n')
		if len(line) > 0 {
			var req request
			var resp response
			if jerr := json.Unmarshal(line, &req); jerr != nil {
				resp = response{ID: -1, Error: fmt.Sprintf("bad request JSON: %v", jerr)}
			} else {
				resp = handle(req)
			}
			out, merr := json.Marshal(resp)
			if merr == nil {
				writer.Write(out)
				writer.WriteByte('\n')
				writer.Flush()
			}
		}
		if err != nil {
			return // stdin closed: parent is gone, exit quietly.
		}
	}
}
