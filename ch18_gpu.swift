// Глава 18. Почему нейросети считают на видеокартах.
//
// 1) Сколько арифметики в одном токене и сколько в одном умножении матриц.
// 2) Одно и то же умножение матриц четырьмя способами: циклами на одном ядре CPU,
//    через Accelerate (библиотека Apple для CPU), нашим ядром на GPU, где каждую
//    клетку результата считает свой поток, и библиотекой Apple для GPU (MPS).
// 3) Пропускная способность памяти GPU и что она значит для скорости генерации.
//
// Accelerate и Metal входят в macOS, ставить ничего не нужно. Части 2 и 3 меряют
// ваш компьютер, поэтому числа у вас будут свои.
//
// Запуск:
//     swift ch18_gpu.swift
// Для честного сравнения циклов (с оптимизациями компилятора):
//     swiftc -O ch18_gpu.swift -o ch18_gpu && ./ch18_gpu

import Foundation
import Accelerate
import Metal
import MetalPerformanceShaders

func fmt(_ x: Double, _ digits: Int = 1) -> String { String(format: "%.\(digits)f", x) }

// ---------------------------------------------------------------------------
// 1) Счёт без замеров.
// ---------------------------------------------------------------------------
let params = 7_000_000_000.0          // открытая модель на 7 млрд параметров
let flopsPerToken = 2 * params        // каждый вес: одно умножение и одно сложение
print("1) Сколько арифметики:")
print("  один токен через модель на 7 млрд параметров ≈ \(fmt(flopsPerToken / 1e9, 0)) млрд операций")
let n = 1024
print("  умножение двух матриц \(n)×\(n): \(n * n) клеток результата,")
print("  в каждой \(n) умножений и \(n) сложений, всего ≈ \(fmt(2 * pow(Double(n), 3) / 1e9, 2)) млрд операций")
print("  клетки не зависят друг от друга: их можно считать одновременно")

// ---------------------------------------------------------------------------
// 2) Одно умножение, четыре способа.
// ---------------------------------------------------------------------------
// Детерминированные матрицы: значения от -0.5 до 0.5, без генератора случайных чисел.
func matrix(_ n: Int, _ seed: Int) -> [Float] {
    (0 ..< n * n).map { Float(($0 * seed + 3) % 17) / 16 - 0.5 }
}

// (а) Три вложенных цикла — так умножение матриц записывают в учебнике.
func matmulLoops(_ a: [Float], _ b: [Float], _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    for i in 0 ..< n {                    // строка результата
        for j in 0 ..< n {                // столбец результата
            var sum: Float = 0
            for k in 0 ..< n { sum += a[i * n + k] * b[k * n + j] }
            c[i * n + j] = sum
        }
    }
    return c
}

// (б) Accelerate: та же формула, но библиотека раскладывает работу по ядрам CPU,
//     векторным инструкциям и матричным блокам процессора.
func matmulAccelerate(_ a: [Float], _ b: [Float], _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(n), vDSP_Length(n), vDSP_Length(n))
    return c
}

// (в) GPU. Ядро (kernel) — функция, которую GPU запускает сразу во множестве потоков.
//     Два внешних цикла исчезли: их заменила сетка потоков, по одному на клетку.
let shaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void matmul(device const float* A [[buffer(0)]],
                   device const float* B [[buffer(1)]],
                   device float*       C [[buffer(2)]],
                   constant uint&      n [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= n || gid.y >= n) return;
    float sum = 0;
    for (uint k = 0; k < n; k++) sum += A[gid.y * n + k] * B[k * n + gid.x];
    C[gid.y * n + gid.x] = sum;
}

// Читает большой буфер: каждый поток складывает свою порцию чисел.
kernel void readAll(device const float4* data [[buffer(0)]],
                    device float*        out  [[buffer(1)]],
                    constant uint&       count [[buffer(2)]],
                    uint id [[thread_position_in_grid]],
                    uint threads [[threads_per_grid]]) {
    float4 sum = 0;
    for (uint i = id; i < count; i += threads) sum += data[i];
    out[id] = sum.x + sum.y + sum.z + sum.w;
}
"""

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    print("\nGPU с поддержкой Metal не найден, части 2 и 3 пропущены.")
    exit(0)
}
let library = try! device.makeLibrary(source: shaderSource, options: nil)
let matmulPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "matmul")!)
let readPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "readAll")!)

// Запускает ядро и возвращает время работы GPU в секундах.
func runOnGPU(_ pipeline: MTLComputePipelineState, grid: MTLSize, group: MTLSize,
              _ setup: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    setup(enc)
    enc.dispatchThreads(grid, threadsPerThreadgroup: group)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return cb.gpuEndTime - cb.gpuStartTime
}

func matmulGPU(_ a: [Float], _ b: [Float], _ n: Int) -> (result: [Float], seconds: Double) {
    let bytes = n * n * MemoryLayout<Float>.size
    let bufA = device.makeBuffer(bytes: a, length: bytes)!
    let bufB = device.makeBuffer(bytes: b, length: bytes)!
    let bufC = device.makeBuffer(length: bytes)!
    var size = UInt32(n)
    var best = Double.infinity
    for _ in 0 ..< 3 {                    // лучший из трёх запусков
        let t = runOnGPU(matmulPipeline, grid: MTLSize(width: n, height: n, depth: 1),
                         group: MTLSize(width: 16, height: 16, depth: 1)) { enc in
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufB, offset: 0, index: 1)
            enc.setBuffer(bufC, offset: 0, index: 2)
            enc.setBytes(&size, length: 4, index: 3)
        }
        best = min(best, t)
    }
    let out = bufC.contents().bindMemory(to: Float.self, capacity: n * n)
    return (Array(UnsafeBufferPointer(start: out, count: n * n)), best)
}

// (г) Для сравнения — библиотечное умножение на GPU (Metal Performance Shaders).
//     Формула та же, но матрицы режутся на плитки, которые ложатся в быструю память
//     рядом с вычислителями, и каждое число из медленной памяти читается реже.
func matmulMPS(_ a: [Float], _ b: [Float], _ n: Int) -> (result: [Float], seconds: Double) {
    let rowBytes = n * MemoryLayout<Float>.size
    let desc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: rowBytes, dataType: .float32)
    let mA = MPSMatrix(buffer: device.makeBuffer(bytes: a, length: n * rowBytes)!, descriptor: desc)
    let mB = MPSMatrix(buffer: device.makeBuffer(bytes: b, length: n * rowBytes)!, descriptor: desc)
    let bufC = device.makeBuffer(length: n * rowBytes)!
    let mC = MPSMatrix(buffer: bufC, descriptor: desc)
    let mul = MPSMatrixMultiplication(device: device, resultRows: n, resultColumns: n, interiorColumns: n)
    var best = Double.infinity
    for _ in 0 ..< 3 {
        let cb = queue.makeCommandBuffer()!
        mul.encode(commandBuffer: cb, leftMatrix: mA, rightMatrix: mB, resultMatrix: mC)
        cb.commit()
        cb.waitUntilCompleted()
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
    }
    let out = bufC.contents().bindMemory(to: Float.self, capacity: n * n)
    return (Array(UnsafeBufferPointer(start: out, count: n * n)), best)
}

func seconds(_ body: () -> Void) -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    body()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
}

func gflops(_ n: Int, _ t: Double) -> Double { 2 * pow(Double(n), 3) / t / 1e9 }

// Сначала проверим, что наши способы считают одно и то же.
let small = 256
let a1 = matrix(small, 5), b1 = matrix(small, 11)
let ref = matmulLoops(a1, b1, small)
let diffAcc = zip(ref, matmulAccelerate(a1, b1, small)).map { abs($0 - $1) }.max()!
let diffGPU = zip(ref, matmulGPU(a1, b1, small).result).map { abs($0 - $1) }.max()!
let diffMPS = zip(ref, matmulMPS(a1, b1, small).result).map { abs($0 - $1) }.max()!
print("\n2) Одно умножение матриц, четыре способа")
print("  проверка на \(small)×\(small): наибольшее расхождение с циклами —",
      "Accelerate \(String(format: "%.1e", diffAcc)), наше ядро \(String(format: "%.1e", diffGPU)),",
      "MPS \(String(format: "%.1e", diffMPS))")

// Циклы медленные, поэтому для них матрица поменьше; сравниваем скорость в GFLOP/s
// (миллиардах операций в секунду), она от размера почти не зависит.
let tLoops = seconds { _ = matmulLoops(a1, b1, small) }
let big = 2048
let a2 = matrix(big, 5), b2 = matrix(big, 11)
_ = matmulAccelerate(a2, b2, big)     // прогрев
var tAcc = Double.infinity
for _ in 0 ..< 3 { tAcc = min(tAcc, seconds { _ = matmulAccelerate(a2, b2, big) }) }
let tGPU = matmulGPU(a2, b2, big).seconds
let tMPS = matmulMPS(a2, b2, big).seconds

let loops = gflops(small, tLoops)
print("  циклы, одно ядро CPU (\(small)×\(small)):  \(fmt(loops, 2)) GFLOP/s")
func ms(_ t: Double) -> String { "\(fmt(t * 1000)) мс" }
print("  Accelerate, CPU (\(big)×\(big)):     \(fmt(gflops(big, tAcc))) GFLOP/s, \(ms(tAcc))",
      "(в \(fmt(gflops(big, tAcc) / loops, 0)) раз быстрее циклов)")
print("  наше ядро на GPU (\(big)×\(big)):    \(fmt(gflops(big, tGPU))) GFLOP/s, \(ms(tGPU))",
      "(в \(fmt(gflops(big, tGPU) / loops, 0)) раз быстрее циклов)")
print("  библиотека Apple на GPU (\(big)×\(big)): \(fmt(gflops(big, tMPS))) GFLOP/s, \(ms(tMPS))",
      "(в \(fmt(gflops(big, tMPS) / loops, 0)) раз быстрее циклов)")

// ---------------------------------------------------------------------------
// 3) Память.
// ---------------------------------------------------------------------------
let floatCount = 256 * 1024 * 1024    // 1 ГиБ чисел float
let data = device.makeBuffer(length: floatCount * 4, options: .storageModePrivate)!
let threads = 64 * 1024
let partial = device.makeBuffer(length: threads * 4)!
var count4 = UInt32(floatCount / 4)
var tRead = Double.infinity
for _ in 0 ..< 5 {
    tRead = min(tRead, runOnGPU(readPipeline, grid: MTLSize(width: threads, height: 1, depth: 1),
                                group: MTLSize(width: 256, height: 1, depth: 1)) { enc in
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBuffer(partial, offset: 0, index: 1)
        enc.setBytes(&count4, length: 4, index: 2)
    })
}
let bandwidth = Double(floatCount * 4) / tRead / 1e9      // ГБ/с
print("\n3) Память")
print("  GPU читает из памяти ≈ \(fmt(bandwidth, 0)) ГБ/с")

// На каждый новый токен модель читает все веса. Поэтому для одного запроса к плотной
// модели потолок скорости генерации — пропускная способность памяти, делённая на размер
// весов в байтах. KV-кэш и прочие обращения к памяти опускаем, они его только снижают.
for (name, bytesPerParam) in [("fp16", 2.0), ("int4", 0.5)] {
    let modelGB = params * bytesPerParam / 1e9
    let tokens = bandwidth / modelGB
    print("  7 млрд параметров в \(name): \(fmt(modelGB)) ГБ весов →",
          "не больше \(fmt(tokens, 0)) токенов/с")
}
let fp16Tokens = bandwidth / (params * 2 / 1e9)
let need = fp16Tokens * flopsPerToken / (gflops(big, tMPS) * 1e9)
print("  для такого темпа хватит ≈ \(fmt(need * 100, 0))% скорости, которую GPU показал в умножении матриц")
