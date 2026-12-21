/*
 * Corrected batch solver for the DGPUBrain apparent-diffusion campaigns.
 *
 * Corrections with respect to q_kernels_pl_explicit8_unit_mass.cu:
 *   1. E/W neighbors are k +/- 1 (x direction).
 *   2. N/S neighbors are l +/- 1 (y direction).
 *   3. Harmonic face coefficients use the same corrected associations.
 *   4. Volumetric export uses all K x L x M physical cells and the +1
 *      ghost-layer offset.
 *   5. --moments-only skips volumetric reconstruction/output in batch runs.
 *
 * The zero-valued outer ghost-element closure is intentionally preserved.
 */

// ../bin/dgpubrain_anomdiff8_unit_mass \
//   --difCoeff ../data/output/axon_ijk_target_100x100x100.dat \
//   --deltas ../data/output/deltas_extracellular_safe_ijk_100.dat \
//   --T 0.02 --alpha 0.01 \
//   --output ../data/results/seed1/moments.csv \
//   --run-name seed1 --no-graph



// ../bin/dgpubrain_anomdiff8_unit_mass \
//   --difCoeff ../data/output/axon_ijk_target_100x100x100.dat \
//   --deltas ../data/output/deltas_extracellular_safe_ijk_100.dat \
//   --T 0.02 \
//   --alpha 0.01 \
//   --output ../data/results/T002_seed1/moments_T002_seed1.csv \
//   --run-name T002_seed1 \
//   --no-graph \
//   2>&1 | tee ../data/results/T002_seed1/run.log

// q_kernels_pl_explicit.cu
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstring>
#include <cerrno>
#include <cctype>
#include <sys/stat.h>
#include <sys/types.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <string>
#include <vector>
#include <array>
#include <limits>
#include <algorithm>
#include <num/Tensor.hpp>
#include <num/Matrices2.hpp>
#include <utils/GNUplot.hpp>


// #include "../../include/structuredgrid.h"
// #include "../../include/cuda_utils.h"
// #include "../../include/gnuplot_i.hpp"

using namespace std;

// -----------------------------------------------------------------------------
// Utilidades para nombres y directorios de salida
// -----------------------------------------------------------------------------
std::string join_path(const std::string& directory, const std::string& filename)
{
    if (directory.empty() || directory == ".")
        return filename;
    if (directory[directory.size() - 1] == '/')
        return directory + filename;
    return directory + "/" + filename;
}

std::string path_basename(const std::string& path)
{
    const std::size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

std::string path_dirname(const std::string& path)
{
    const std::size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos)
        return ".";
    if (pos == 0)
        return path.substr(0, 1);
    return path.substr(0, pos);
}

std::string strip_extension(const std::string& filename)
{
    const std::size_t pos = filename.find_last_of('.');
    if (pos == std::string::npos || pos == 0)
        return filename;
    return filename.substr(0, pos);
}

std::string sanitize_run_name(const std::string& value)
{
    std::string result;
    result.reserve(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(value[i]);
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.')
            result.push_back(static_cast<char>(ch));
        else
            result.push_back('_');
    }
    if (result.empty())
        result = "run";
    return result;
}

bool file_exists(const std::string& path)
{
    struct stat info;
    return stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

bool directory_exists(const std::string& path)
{
    struct stat info;
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

bool ensure_directory_recursive(const std::string& path)
{
    if (path.empty() || path == ".")
        return true;
    if (directory_exists(path))
        return true;

    std::string current;
    std::size_t start = 0;
    if (path[0] == '/') {
        current = "/";
        start = 1;
    }

    while (start <= path.size()) {
        const std::size_t end = path.find('/', start);
        const std::string part = path.substr(
            start,
            (end == std::string::npos) ? std::string::npos : end - start);

        if (!part.empty() && part != ".") {
            if (!current.empty() && current[current.size() - 1] != '/')
                current += "/";
            current += part;

            if (!directory_exists(current)) {
                if (mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                    std::cerr << "Error: no se pudo crear el directorio "
                              << current << ": " << std::strerror(errno) << std::endl;
                    return false;
                }
            }
        }

        if (end == std::string::npos)
            break;
        start = end + 1;
    }

    return directory_exists(path);
}

std::string make_delta_suffix(std::size_t idelta)
{
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), "%03zu", idelta);
    return std::string(suffix);
}

struct DeltaOutputPaths {
    std::string field;
    std::string graphic;
    std::string cutXY;
    std::string cutYZ;
    std::string cutXZ;
    std::string rawDiffusion;
    std::string metadata;
};

std::string make_mask_output_name(const std::string& outputDir,
                                  const std::string& runName,
                                  int K, int L, int M)
{
    return join_path(outputDir,
        runName + "_axon_mask_" +
        std::to_string(K) + "x" +
        std::to_string(L) + "x" +
        std::to_string(M) + ".raw");
}

DeltaOutputPaths make_delta_output_paths(const std::string& outputDir,
                                         const std::string& runName,
                                         std::size_t idelta,
                                         int srcI, int srcJ, int srcK,
                                         int K, int L, int M)
{
    const std::string suffix = make_delta_suffix(idelta);
    char sourceBuffer[96];
    std::snprintf(sourceBuffer, sizeof(sourceBuffer),
                  "_i%03d_j%03d_k%03d", srcI, srcJ, srcK);
    const std::string deltaTag = suffix + std::string(sourceBuffer);
    const std::string prefix = runName + "_";

    DeltaOutputPaths paths;
    paths.field = join_path(outputDir,
        prefix + "h_uc_field_delta_" + deltaTag + ".txt");
    paths.graphic = join_path(outputDir,
        prefix + "h_uc_field_for_graphic_delta_" + deltaTag + ".txt");
    paths.cutXY = join_path(outputDir,
        prefix + "h_uc_cut_XY_center_delta_" + deltaTag + ".txt");
    paths.cutYZ = join_path(outputDir,
        prefix + "h_uc_cut_YZ_center_delta_" + deltaTag + ".txt");
    paths.cutXZ = join_path(outputDir,
        prefix + "h_uc_cut_XZ_center_delta_" + deltaTag + ".txt");
    paths.rawDiffusion = join_path(outputDir,
        prefix + "diffusion_final_delta_" + deltaTag + "_" +
        std::to_string(K) + "x" +
        std::to_string(L) + "x" +
        std::to_string(M) + ".raw");
    paths.metadata = join_path(outputDir,
        prefix + "volume_meta_delta_" + deltaTag + "_" +
        std::to_string(K) + "x" +
        std::to_string(L) + "x" +
        std::to_string(M) + ".txt");
    return paths;
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__      \
                      << " -> " << cudaGetErrorString(err__) << std::endl;      \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                       \
    } while (0)

enum MomentIndex {
    MOM_MASS = 0,
    MOM_X,
    MOM_Y,
    MOM_Z,
    MOM_XX,
    MOM_YY,
    MOM_ZZ,
    MOM_XY,
    MOM_XZ,
    MOM_YZ,
    MOM_COUNT
};

struct Moments10 {
    double v[MOM_COUNT];
};

__host__ __device__ inline Moments10 zero_moments()
{
    Moments10 result;
    #pragma unroll
    for (int i = 0; i < MOM_COUNT; ++i)
        result.v[i] = 0.0;
    return result;
}

__host__ __device__ inline void add_moments(Moments10& dst,
                                             const Moments10& src)
{
    #pragma unroll
    for (int i = 0; i < MOM_COUNT; ++i)
        dst.v[i] += src.v[i];
}

/*
 * Calcula, por bloques, los diez momentos necesarios para obtener Sigma:
 *
 *   int u, int x u, int y u, int z u,
 *   int x^2 u, int y^2 u, int z^2 u,
 *   int x y u, int x z u, int y z u.
 *
 * La integración es exacta para la aproximación Q1 trilineal sobre
 * hexaedros rectangulares. No se evalúan puntos de cuadratura: se usan
 * directamente las integrales exactas de las ocho funciones base nodales.
 */
__global__ void kernel_moments_partial(
    TensorView3D<float,8> u,
    TensorView3D<float,1> difCoeff,
    Moments10* partial,
    int K, int L, int M,
    double a, double c, double e,
    double dx, double dy, double dz)
{
    extern __shared__ Moments10 shared[];

    Moments10 local = zero_moments();

    const std::size_t total = static_cast<std::size_t>(K) * L * M;
    const std::size_t globalThread =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;

    const double cellVolumeOver8 = dx * dy * dz / 8.0;
    const double dxOver6 = dx / 6.0;
    const double dyOver6 = dy / 6.0;
    const double dzOver6 = dz / 6.0;
    const double dx2Over12 = dx * dx / 12.0;
    const double dy2Over12 = dy * dy / 12.0;
    const double dz2Over12 = dz * dz / 12.0;

    // Orden nodal consistente con phi0,...,phi7 del programa.
    const int signX[8] = {-1, -1,  1,  1, -1, -1,  1,  1};
    const int signY[8] = {-1,  1,  1, -1, -1,  1,  1, -1};
    const int signZ[8] = {-1, -1, -1, -1,  1,  1,  1,  1};

    for (std::size_t tid = globalThread; tid < total; tid += stride) {
        const int m0 = static_cast<int>(tid % M);
        const int tmp = static_cast<int>(tid / M);
        const int l0 = tmp % L;
        const int k0 = tmp / L;

        // Celdas físicas: 1,...,K/L/M; 0 y K+1 son ghost cells.
        const int k = k0 + 1;
        const int l = l0 + 1;
        const int m = m0 + 1;

        // Solo se integra el espacio extracelular.
        if (difCoeff(k,l,m) <= 0.0f)
            continue;

        const double xc = a + (static_cast<double>(k0) + 0.5) * dx;
        const double yc = c + (static_cast<double>(l0) + 0.5) * dy;
        const double zc = e + (static_cast<double>(m0) + 0.5) * dz;

        #pragma unroll
        for (int node = 0; node < 8; ++node) {
            const double un = static_cast<double>(u(k,l,m,node));
            const double w  = cellVolumeOver8 * un;

            // Primer momento de coordenada condicionado a cada base nodal.
            const double ex = xc + static_cast<double>(signX[node]) * dxOver6;
            const double ey = yc + static_cast<double>(signY[node]) * dyOver6;
            const double ez = zc + static_cast<double>(signZ[node]) * dzOver6;

            // Segundo momento exacto condicionado a cada base nodal.
            const double ex2 = xc * xc
                             + static_cast<double>(signX[node]) * xc * dx / 3.0
                             + dx2Over12;
            const double ey2 = yc * yc
                             + static_cast<double>(signY[node]) * yc * dy / 3.0
                             + dy2Over12;
            const double ez2 = zc * zc
                             + static_cast<double>(signZ[node]) * zc * dz / 3.0
                             + dz2Over12;

            local.v[MOM_MASS] += w;
            local.v[MOM_X]    += w * ex;
            local.v[MOM_Y]    += w * ey;
            local.v[MOM_Z]    += w * ez;
            local.v[MOM_XX]   += w * ex2;
            local.v[MOM_YY]   += w * ey2;
            local.v[MOM_ZZ]   += w * ez2;
            local.v[MOM_XY]   += w * ex * ey;
            local.v[MOM_XZ]   += w * ex * ez;
            local.v[MOM_YZ]   += w * ey * ez;
        }
    }

    shared[threadIdx.x] = local;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            add_moments(shared[threadIdx.x], shared[threadIdx.x + offset]);
        __syncthreads();
    }

    if (threadIdx.x == 0)
        partial[blockIdx.x] = shared[0];
}

__global__ void kernel_reduce_moments(const Moments10* input,
                                      Moments10* output,
                                      std::size_t n)
{
    extern __shared__ Moments10 shared[];

    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * (2 * blockDim.x)
        + threadIdx.x;

    Moments10 local = zero_moments();

    if (i < n)
        add_moments(local, input[i]);
    if (i + blockDim.x < n)
        add_moments(local, input[i + blockDim.x]);

    shared[threadIdx.x] = local;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            add_moments(shared[threadIdx.x], shared[threadIdx.x + offset]);
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = shared[0];
}

Moments10 compute_moments_cuda(TensorView3D<float,8> u,
                               TensorView3D<float,1> difCoeff,
                               int K, int L, int M,
                               double a, double c, double e,
                               double dx, double dy, double dz)
{
    constexpr int blockSize = 256;
    const std::size_t total = static_cast<std::size_t>(K) * L * M;

    // Un número acotado de bloques permite que cada hilo procese varias
    // celdas mediante grid-stride y mantiene pequeña la reducción posterior.
    std::size_t initialBlocks =
        (total + blockSize - 1) / blockSize;
    initialBlocks = std::min<std::size_t>(initialBlocks, 4096);
    if (initialBlocks == 0)
        initialBlocks = 1;

    Moments10* d_bufferA = nullptr;
    Moments10* d_bufferB = nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bufferA),
                          initialBlocks * sizeof(Moments10)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bufferB),
                          initialBlocks * sizeof(Moments10)));

    const std::size_t sharedBytes = blockSize * sizeof(Moments10);

    kernel_moments_partial<<<static_cast<unsigned int>(initialBlocks),
                             blockSize,
                             sharedBytes>>>(
        u, difCoeff, d_bufferA,
        K, L, M, a, c, e, dx, dy, dz);
    CUDA_CHECK(cudaGetLastError());

    std::size_t n = initialBlocks;
    Moments10* input = d_bufferA;
    Moments10* output = d_bufferB;

    while (n > 1) {
        const std::size_t blocks =
            (n + 2 * blockSize - 1) / (2 * blockSize);

        kernel_reduce_moments<<<static_cast<unsigned int>(blocks),
                                blockSize,
                                sharedBytes>>>(input, output, n);
        CUDA_CHECK(cudaGetLastError());

        n = blocks;
        std::swap(input, output);
    }

    Moments10 hostResult = zero_moments();
    CUDA_CHECK(cudaMemcpy(&hostResult, input, sizeof(Moments10),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_bufferA));
    CUDA_CHECK(cudaFree(d_bufferB));

    return hostResult;
}

struct CovarianceData {
    double mass;
    double mean[3];
    double sigma[3][3];
};

CovarianceData covariance_from_moments(const Moments10& moments)
{
    CovarianceData result{};
    result.mass = moments.v[MOM_MASS];

    if (!(result.mass > 0.0)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < 3; ++i) {
            result.mean[i] = nan;
            for (int j = 0; j < 3; ++j)
                result.sigma[i][j] = nan;
        }
        return result;
    }

    result.mean[0] = moments.v[MOM_X] / result.mass;
    result.mean[1] = moments.v[MOM_Y] / result.mass;
    result.mean[2] = moments.v[MOM_Z] / result.mass;

    result.sigma[0][0] = moments.v[MOM_XX] / result.mass
                       - result.mean[0] * result.mean[0];
    result.sigma[1][1] = moments.v[MOM_YY] / result.mass
                       - result.mean[1] * result.mean[1];
    result.sigma[2][2] = moments.v[MOM_ZZ] / result.mass
                       - result.mean[2] * result.mean[2];

    result.sigma[0][1] = result.sigma[1][0] =
        moments.v[MOM_XY] / result.mass - result.mean[0] * result.mean[1];
    result.sigma[0][2] = result.sigma[2][0] =
        moments.v[MOM_XZ] / result.mass - result.mean[0] * result.mean[2];
    result.sigma[1][2] = result.sigma[2][1] =
        moments.v[MOM_YZ] / result.mass - result.mean[1] * result.mean[2];

    return result;
}

void print_covariance(const std::string& label,
                      const CovarianceData& data)
{
    std::cout << std::scientific << std::setprecision(12);
    std::cout << "\n[" << label << "]\n";
    std::cout << "Mass = " << data.mass << "\n";
    std::cout << "Mean = ("
              << data.mean[0] << ", "
              << data.mean[1] << ", "
              << data.mean[2] << ")\n";
    std::cout << "Sigma =\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << "  [ ";
        for (int j = 0; j < 3; ++j)
            std::cout << std::setw(18) << data.sigma[i][j] << " ";
        std::cout << "]\n";
    }
}

void print_corrected_diffusion_tensor(const CovarianceData& initial,
                                      const CovarianceData& final,
                                      double T)
{
    if (!(T > 0.0))
        return;

    std::cout << "\n[Corrected covariance increment]\n";
    std::cout << "DeltaSigma = Sigma(T) - Sigma(0)\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << "  [ ";
        for (int j = 0; j < 3; ++j)
            std::cout << std::setw(18)
                      << (final.sigma[i][j] - initial.sigma[i][j]) << " ";
        std::cout << "]\n";
    }

    std::cout << "\n[D_app = DeltaSigma/(2T)]\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << "  [ ";
        for (int j = 0; j < 3; ++j)
            std::cout << std::setw(18)
                      << (final.sigma[i][j] - initial.sigma[i][j])
                         / (2.0 * T)
                      << " ";
        std::cout << "]\n";
    }
}


// -----------------------------------------------------------------------------
// Funciones base de reconstrucción
// -----------------------------------------------------------------------------
inline float phi0(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkp12)/(xkl12-xkp12))*((y-ylp12)/(yll12-ylp12))*((z-zmp12)/(zml12-zmp12));
}

inline float phi1(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkp12)/(xkl12-xkp12))*((y-yll12)/(ylp12-yll12))*((z-zmp12)/(zml12-zmp12));
}

inline float phi2(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkl12)/(xkp12-xkl12))*((y-yll12)/(ylp12-yll12))*((z-zmp12)/(zml12-zmp12));
}

inline float phi3(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkl12)/(xkp12-xkl12))*((y-ylp12)/(yll12-ylp12))*((z-zmp12)/(zml12-zmp12));
}

inline float phi4(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkp12)/(xkl12-xkp12))*((y-ylp12)/(yll12-ylp12))*((z-zml12)/(zmp12-zml12));
}

inline float phi5(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkp12)/(xkl12-xkp12))*((y-yll12)/(ylp12-yll12))*((z-zml12)/(zmp12-zml12));
}

inline float phi6(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkl12)/(xkp12-xkl12))*((y-yll12)/(ylp12-yll12))*((z-zml12)/(zmp12-zml12));
}

inline float phi7(float x,float y,float z,float xkl12,float xkp12,float yll12,float ylp12,float zml12,float zmp12){
    return ((x-xkl12)/(xkp12-xkl12))*((y-ylp12)/(yll12-ylp12))*((z-zml12)/(zmp12-zml12));
}

// -----------------------------------------------------------------------------
// Multiplicación matricial 8x8 * vec8
// -----------------------------------------------------------------------------
__device__ inline void mat8_mul_vec8(const float* __restrict__ A, const float x[8], float y[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += A[i*8 + j] * x[j];
        y[i] = acc;
    }
}

// -----------------------------------------------------------------------------
// Lectura de tamaño desde archivo difCoeff
// -----------------------------------------------------------------------------
void get_difCoeff_size(const std::string& filename, int& K, int& L, int& M)
{
    if (filename.empty()) return;

    std::ifstream infile(filename.c_str());
    if (!infile.is_open()) {
        std::cerr << "Error: no se pudo abrir el archivo " << filename << std::endl;
        exit(EXIT_FAILURE);
    }

    int i, j, k;
    float bv;
    int maxI = -1, maxJ = -1, maxK = -1;
    long long nLines = 0;

    while (infile >> i >> j >> k >> bv) {
        if (i > maxI) maxI = i;
        if (j > maxJ) maxJ = j;
        if (k > maxK) maxK = k;
        nLines++;
    }

    if (nLines == 0 || maxI < 0 || maxJ < 0 || maxK < 0) {
        std::cerr << "Error: archivo de difCoeff vacio o con formato invalido: "
                  << filename << std::endl;
        exit(EXIT_FAILURE);
    }

    K = maxI + 1;
    L = maxJ + 1;
    M = maxK + 1;

    std::cout << "[difCoeff] Archivo: " << filename << std::endl;
    std::cout << "[difCoeff] Dimensiones detectadas: "
              << "K=" << K << ", L=" << L << ", M=" << M
              << " lineas=" << nLines << std::endl;
}

// -----------------------------------------------------------------------------
// Carga de coeficiente de difusión
// -----------------------------------------------------------------------------
void load_difCoeff(const std::string& filename, TensorHost3D<float,1>& h_difCoeff, int K, int L, int M)
{
    if (filename.empty()) {
        std::cout << "[difCoeff] Sin archivo: usando D = 1 en todo el dominio." << std::endl;
        for (int k = 0; k < K+2; k++)
            for (int l = 0; l < L+2; l++)
                for (int m = 0; m < M+2; m++)
                    h_difCoeff(k, l, m) = 1.0f;
        return;
    }

    std::ifstream infile(filename.c_str());
    if (!infile.is_open()) {
        std::cerr << "Error: no se pudo abrir el archivo " << filename << std::endl;
        exit(EXIT_FAILURE);
    }

    for (int k = 0; k < K+2; k++)
        for (int l = 0; l < L+2; l++)
            for (int m = 0; m < M+2; m++)
                h_difCoeff(k, l, m) = 0.0f;

    int i, j, k;
    float bv;
    long long nLoaded = 0;

    while (infile >> i >> j >> k >> bv) {
        if (i < 0 || i >= K || j < 0 || j >= L || k < 0 || k >= M) {
            std::cerr << "Error: indice fuera de rango en " << filename
                      << ": " << i << " " << j << " " << k << std::endl;
            exit(EXIT_FAILURE);
        }
        h_difCoeff(i+1, j+1, k+1) = bv;
        nLoaded++;
    }

    infile.close();
    std::cout << "[difCoeff] Coeficientes cargados: " << nLoaded << std::endl;
}

void fill_difCoeff_ghosts(
    TensorHost3D<float,1>& D,
    int K, int L, int M)
{
    for (int k = 0; k < K + 2; ++k) {
        for (int l = 0; l < L + 2; ++l) {
            for (int m = 0; m < M + 2; ++m) {

                const bool isGhost =
                    (k == 0 || k == K + 1 ||
                     l == 0 || l == L + 1 ||
                     m == 0 || m == M + 1);

                if (!isGhost) {
                    continue;
                }

                const int kk = std::max(1, std::min(k, K));
                const int ll = std::max(1, std::min(l, L));
                const int mm = std::max(1, std::min(m, M));

                D(k,l,m) = D(kk,ll,mm);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Lectura de deltas desde archivo i j k val
// -----------------------------------------------------------------------------
struct DeltaPoint {
    int i, j, k;
};

std::vector<DeltaPoint> load_deltas(const std::string& filename, int K, int L, int M)
{
    std::ifstream in(filename.c_str());
    if (!in.is_open()) {
        std::cerr << "Error: no se pudo abrir el archivo de deltas " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::vector<DeltaPoint> deltas;
    int i, j, k, tag;
    while (in >> i >> j >> k >> tag) {
        if (i < 0 || i >= K || j < 0 || j >= L || k < 0 || k >= M) {
            std::cerr << "Error: delta fuera de rango: "
                      << i << " " << j << " " << k << std::endl;
            std::exit(EXIT_FAILURE);
        }
        deltas.push_back({i, j, k});
    }

    if (deltas.empty()) {
        std::cerr << "Error: el archivo de deltas esta vacio o mal formateado: "
                  << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::cout << "[deltas] Archivo: " << filename << std::endl;
    std::cout << "[deltas] Numero de deltas leidas: " << deltas.size() << std::endl;
    return deltas;
}


// -----------------------------------------------------------------------------
// Resultados de momentos y tensor aparente para cada delta
// -----------------------------------------------------------------------------
struct DeltaMomentResult {
    CovarianceData initial;
    CovarianceData final;
    double dapp[3][3];
    double relativeMassChange;
};

DeltaMomentResult build_delta_moment_result(const CovarianceData& initial,
                                             const CovarianceData& final,
                                             double T)
{
    DeltaMomentResult result{};
    result.initial = initial;
    result.final = final;

    result.relativeMassChange =
        (initial.mass != 0.0)
        ? (final.mass - initial.mass) / initial.mass
        : std::numeric_limits<double>::quiet_NaN();

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            result.dapp[i][j] =
                (T > 0.0)
                ? (final.sigma[i][j] - initial.sigma[i][j]) / (2.0 * T)
                : std::numeric_limits<double>::quiet_NaN();
        }
    }

    return result;
}

void print_delta_moment_result(std::size_t idelta,
                               const DeltaPoint& source,
                               const DeltaMomentResult& result)
{
    std::cout << std::scientific << std::setprecision(12);
    std::cout << "\n==================================================\n";
    std::cout << "[Delta " << idelta << "] source = ("
              << source.i << ", " << source.j << ", " << source.k << ")\n";

    print_covariance("Initial state", result.initial);
    print_covariance("Final state", result.final);

    std::cout << "Relative mass change = "
              << result.relativeMassChange << "\n";
    std::cout << "Relative mass loss   = "
              << -result.relativeMassChange << "\n";

    std::cout << "\n[D_app = (Sigma(T)-Sigma(0))/(2T)]\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << "  [ ";
        for (int j = 0; j < 3; ++j)
            std::cout << std::setw(18) << result.dapp[i][j] << " ";
        std::cout << "]\n";
    }
}

std::string make_moments_summary_name(const std::string& outputDir,
                                      const std::string& runName,
                                      int K, int L, int M,
                                      double T)
{
    std::ostringstream name;
    name << "delta_moments_summary_"
         << runName << "_"
         << K << "x" << L << "x" << M
         << "_T" << std::fixed << std::setprecision(6) << T
         << ".csv";
    return join_path(outputDir, name.str());
}

void save_delta_moment_results(const std::vector<DeltaPoint>& deltas,
                               const std::vector<DeltaMomentResult>& results,
                               int K, int L, int M,
                               double T,
                               const std::string& filename)
{
    if (deltas.size() != results.size()) {
        std::cerr << "Error: numero de deltas y resultados de momentos no coincide.\n";
        return;
    }

    std::ofstream out(filename.c_str());
    if (!out.is_open()) {
        std::cerr << "Error: no se pudo crear " << filename << "\n";
        return;
    }

    out << std::scientific << std::setprecision(15);
    out << "delta_index,i,j,k,T,"
        << "mass0,massT,relative_mass_change,relative_mass_loss,"
        << "mean0_x,mean0_y,mean0_z,meanT_x,meanT_y,meanT_z,"
        << "sigma0_xx,sigma0_yy,sigma0_zz,sigma0_xy,sigma0_xz,sigma0_yz,"
        << "sigmaT_xx,sigmaT_yy,sigmaT_zz,sigmaT_xy,sigmaT_xz,sigmaT_yz,"
        << "Dxx,Dyy,Dzz,Dxy,Dxz,Dyz,MD\n";

    double averageD[3][3] = {{0.0,0.0,0.0},{0.0,0.0,0.0},{0.0,0.0,0.0}};
    double averageMassLoss = 0.0;

    for (std::size_t n = 0; n < results.size(); ++n) {
        const DeltaMomentResult& r = results[n];
        const double md = (r.dapp[0][0] + r.dapp[1][1] + r.dapp[2][2]) / 3.0;

        out << n << ","
            << deltas[n].i << "," << deltas[n].j << "," << deltas[n].k << ","
            << T << ","
            << r.initial.mass << "," << r.final.mass << ","
            << r.relativeMassChange << "," << -r.relativeMassChange << ","
            << r.initial.mean[0] << "," << r.initial.mean[1] << "," << r.initial.mean[2] << ","
            << r.final.mean[0] << "," << r.final.mean[1] << "," << r.final.mean[2] << ","
            << r.initial.sigma[0][0] << "," << r.initial.sigma[1][1] << "," << r.initial.sigma[2][2] << ","
            << r.initial.sigma[0][1] << "," << r.initial.sigma[0][2] << "," << r.initial.sigma[1][2] << ","
            << r.final.sigma[0][0] << "," << r.final.sigma[1][1] << "," << r.final.sigma[2][2] << ","
            << r.final.sigma[0][1] << "," << r.final.sigma[0][2] << "," << r.final.sigma[1][2] << ","
            << r.dapp[0][0] << "," << r.dapp[1][1] << "," << r.dapp[2][2] << ","
            << r.dapp[0][1] << "," << r.dapp[0][2] << "," << r.dapp[1][2] << ","
            << md << "\n";

        averageMassLoss += -r.relativeMassChange;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                averageD[i][j] += r.dapp[i][j];
    }

    out.close();

    if (!results.empty()) {
        const double invN = 1.0 / static_cast<double>(results.size());
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                averageD[i][j] *= invN;
        averageMassLoss *= invN;

        std::cout << "\n[Average apparent diffusion tensor over "
                  << results.size() << " deltas]\n";
        for (int i = 0; i < 3; ++i) {
            std::cout << "  [ ";
            for (int j = 0; j < 3; ++j)
                std::cout << std::setw(18) << averageD[i][j] << " ";
            std::cout << "]\n";
        }
        std::cout << "Average MD = "
                  << (averageD[0][0] + averageD[1][1] + averageD[2][2]) / 3.0
                  << "\n";
        std::cout << "Average relative mass loss = "
                  << averageMassLoss << "\n";
    }

    std::cout << "Moments summary saved to: " << filename << "\n";
}

// -----------------------------------------------------------------------------
// Inicialización de u con una sola delta
// -----------------------------------------------------------------------------
__global__ void init_uklm_delta(TensorView3D<float,8> u, int K, int L, int M,
                                int srcI, int srcJ, int srcK,
                                float sourceValue)
{
    const std::size_t total = (std::size_t)K * L * M;
    const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int m = tid % M;
    int t = (int)(tid / M);
    int l = t % L;
    int k = t / L;

    k++; l++; m++;

    if (k >= 1 && k <= K && l >= 1 && l <= L && m >= 1 && m <= M) {
        const float val =
            (k == srcI + 1 && l == srcJ + 1 && m == srcK + 1)
            ? sourceValue
            : 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c)
            u(k, l, m, c) = val;
    }
}

// -----------------------------------------------------------------------------
// Kernels numéricos
// -----------------------------------------------------------------------------
__global__ void kernel_q(TensorView3D<float,8> u,
                         TensorView3D<float,8> q0,
                         TensorView3D<float,8> q1,
                         TensorView3D<float,8> q2,
                         int K, int L, int M,
                         float dx, float dy, float dz)
{
    const std::size_t total = (std::size_t)K*L*M;
    const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int m = tid % M;
    int t = (int)(tid / M);
    int l = t % L;
    int k = t / L;

    k++; l++; m++;

    if (k >= 1 && k <= K && l >= 1 && l <= L && m >= 1 && m <= M) {

        float uc[8], uEpl[8], uWpl[8], uNpl[8], uSpl[8], uTpl[8], uBpl[8];
        float t1q0[8],t2q0[8],t3q0[8],t4q0[8],tx[8];
        float t1q1[8],t2q1[8],t3q1[8],t4q1[8],ty[8];
        float t1q2[8],t2q2[8],t3q2[8],t4q2[8],tz[8];

#pragma unroll
        for (int c=0;c<8;++c){
            uc[c]   = u(k,l,m,c);
            // E/W are the faces normal to x; N/S are normal to y.
            uEpl[c] = u(k+1,l,m,c);
            uWpl[c] = u(k-1,l,m,c);

            uNpl[c] = u(k,l+1,m,c);
            uSpl[c] = u(k,l-1,m,c);

            uTpl[c] = u(k,l,m+1,c);
            uBpl[c] = u(k,l,m-1,c);
        }

        mat8_mul_vec8(MlInv_MEll, uc,   t1q0);
        mat8_mul_vec8(MlInv_MEpl, uEpl, t2q0);
        mat8_mul_vec8(MlInv_MWll, uc,   t3q0);
        mat8_mul_vec8(MlInv_MWpl, uWpl, t4q0);
        mat8_mul_vec8(MlInv_Mx,   uc,   tx);

        mat8_mul_vec8(MlInv_MNll, uc,   t1q1);
        mat8_mul_vec8(MlInv_MNpl, uNpl, t2q1);
        mat8_mul_vec8(MlInv_MSll, uc,   t3q1);
        mat8_mul_vec8(MlInv_MSpl, uSpl, t4q1);
        mat8_mul_vec8(MlInv_My,   uc,   ty);

        mat8_mul_vec8(MlInv_MTll, uc,   t1q2);
        mat8_mul_vec8(MlInv_MTpl, uTpl, t2q2);
        mat8_mul_vec8(MlInv_MBll, uc,   t3q2);
        mat8_mul_vec8(MlInv_MBpl, uBpl, t4q2);
        mat8_mul_vec8(MlInv_Mz,   uc,   tz);

#pragma unroll
        for (int c=0;c<8;++c){
            q0(k,l,m,c) = 6.0f/dx * (-0.5f*t1q0[c] - 0.5f*t2q0[c] + 0.5f*t3q0[c] + 0.5f*t4q0[c]) - 3.0f/dx*tx[c];
            q1(k,l,m,c) = 6.0f/dy * (-0.5f*t1q1[c] - 0.5f*t2q1[c] + 0.5f*t3q1[c] + 0.5f*t4q1[c]) - 3.0f/dy*ty[c];
            q2(k,l,m,c) = 6.0f/dz * (-0.5f*t1q2[c] - 0.5f*t2q2[c] + 0.5f*t3q2[c] + 0.5f*t4q2[c]) - 3.0f/dz*tz[c];
        }
    }
}

__global__ void kernel_rhsf(TensorView3D<float,8> q0,
                            TensorView3D<float,8> q1,
                            TensorView3D<float,8> q2,
                            TensorView3D<float,8> f,
                            int K, int L, int M,
                            float dx, float dy, float dz,
                            TensorView3D<float,1> difCoeff)
{
    const std::size_t total = (std::size_t)K*L*M;
    const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int m = tid % M;
    int t = (int)(tid / M);
    int l = t % L;
    int k = t / L;

    k++; l++; m++;

    if (k >= 1 && k <= K && l >= 1 && l <= L && m >= 1 && m <= M) {

        float q0c[8], q0Epl[8], q0Wpl[8];
        float q1c[8], q1Npl[8], q1Spl[8];
        float q2c[8], q2Tpl[8], q2Bpl[8];

        float t1q0[8],t2q0[8],t3q0[8],t4q0[8];
        float t1q1[8],t2q1[8],t3q1[8],t4q1[8];
        float t1q2[8],t2q2[8],t3q2[8],t4q2[8];
        float tx[8], ty[8], tz[8];

        float kE,kW,kN,kS,kT,kB;
        float kx,ky,kz;

#pragma unroll
        for (int c=0;c<8;++c){
            q0c[c]   = q0(k,l,m,c);
            q0Epl[c] = q0(k+1,l,m,c);
            q0Wpl[c] = q0(k-1,l,m,c);

            q1c[c]   = q1(k,l,m,c);
            q1Npl[c] = q1(k,l+1,m,c);
            q1Spl[c] = q1(k,l-1,m,c);

            q2c[c]   = q2(k,l,m,c);
            q2Tpl[c] = q2(k,l,m+1,c);
            q2Bpl[c] = q2(k,l,m-1,c);
        }

        if(difCoeff(k,l,m) + difCoeff(k+1,l,m) > 0)
            kE = 2.0f*(difCoeff(k,l,m)*difCoeff(k+1,l,m)) /(difCoeff(k,l,m) + difCoeff(k+1,l,m));
        else
            kE = 0.0f;

        if(difCoeff(k,l,m) + difCoeff(k-1,l,m) > 0)
            kW = 2.0f*(difCoeff(k,l,m)*difCoeff(k-1,l,m)) /(difCoeff(k,l,m) + difCoeff(k-1,l,m));
        else
            kW = 0.0f;

        if(difCoeff(k,l,m) + difCoeff(k,l+1,m) > 0)
            kN = 2.0f*(difCoeff(k,l,m)*difCoeff(k,l+1,m)) /(difCoeff(k,l,m) + difCoeff(k,l+1,m));
        else
            kN = 0.0f;

        if(difCoeff(k,l,m) + difCoeff(k,l-1,m) > 0)
            kS = 2.0f*(difCoeff(k,l,m)*difCoeff(k,l-1,m)) /(difCoeff(k,l,m) + difCoeff(k,l-1,m));
        else
            kS = 0.0f;

        if(difCoeff(k,l,m) + difCoeff(k,l,m+1) > 0)
            kT = 2.0f*(difCoeff(k,l,m)*difCoeff(k,l,m+1)) /(difCoeff(k,l,m) + difCoeff(k,l,m+1));
        else
            kT = 0.0f;

        if(difCoeff(k,l,m) + difCoeff(k,l,m-1) > 0)
            kB = 2.0f*(difCoeff(k,l,m)*difCoeff(k,l,m-1)) /(difCoeff(k,l,m) + difCoeff(k,l,m-1));
        else
            kB = 0.0f;

        kx = difCoeff(k,l,m);
        ky = difCoeff(k,l,m);
        kz = difCoeff(k,l,m);

        mat8_mul_vec8(MlInv_MEll, q0c,   t1q0);
        mat8_mul_vec8(MlInv_MEpl, q0Epl, t2q0);
        mat8_mul_vec8(MlInv_MWll, q0c,   t3q0);
        mat8_mul_vec8(MlInv_MWpl, q0Wpl, t4q0);
        mat8_mul_vec8(MlInv_Mx,   q0c,   tx);

        mat8_mul_vec8(MlInv_MNll, q1c,   t1q1);
        mat8_mul_vec8(MlInv_MNpl, q1Npl, t2q1);
        mat8_mul_vec8(MlInv_MSll, q1c,   t3q1);
        mat8_mul_vec8(MlInv_MSpl, q1Spl, t4q1);
        mat8_mul_vec8(MlInv_My,   q1c,   ty);

        mat8_mul_vec8(MlInv_MTll, q2c,   t1q2);
        mat8_mul_vec8(MlInv_MTpl, q2Tpl, t2q2);
        mat8_mul_vec8(MlInv_MBll, q2c,   t3q2);
        mat8_mul_vec8(MlInv_MBpl, q2Bpl, t4q2);
        mat8_mul_vec8(MlInv_Mz,   q2c,   tz);

#pragma unroll
        for (int c=0;c<8;++c){
            f(k,l,m,c) =
                kE*(6.0f/dx)*(-0.5f*t1q0[c] - 0.5f*t2q0[c]) +
                kW*(6.0f/dx)*( 0.5f*t3q0[c] + 0.5f*t4q0[c]) -
                kx*(3.0f/dx)*tx[c] +

                kN*(6.0f/dy)*(-0.5f*t1q1[c] - 0.5f*t2q1[c]) +
                kS*(6.0f/dy)*( 0.5f*t3q1[c] + 0.5f*t4q1[c]) -
                ky*(3.0f/dy)*ty[c] +

                kT*(6.0f/dz)*(-0.5f*t1q2[c] - 0.5f*t2q2[c]) +
                kB*(6.0f/dz)*( 0.5f*t3q2[c] + 0.5f*t4q2[c]) -
                kz*(3.0f/dz)*tz[c];
        }
    }
}

__global__ void kernel_euler(TensorView3D<float,8> f, TensorView3D<float,8> u, int K, int L, int M, float dt)
{
    const std::size_t total = (std::size_t)K*L*M;
    const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int m = tid % M;
    int t = (int)(tid / M);
    int l = t % L;
    int k = t / L;

    k++; l++; m++;

    if(k >= 1 && k <= K && l >= 1 && l <= L && m >= 1 && m <= M){
#pragma unroll
        for (int c=0;c<8;++c){
            u(k,l,m,c) += dt*f(k,l,m,c);
        }
    }
}

__global__ void kernel_boundary_conditions(TensorView3D<float,8> u, int K, int L, int M)
{
    const std::size_t total = (std::size_t)K * L * M;
    const std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int m0 = tid % M;
    int t = (int)(tid / M);
    int l0 = t % L;
    int k0 = t / L;

    int k = k0 + 1;
    int l = l0 + 1;
    int m = m0 + 1;

#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (l == L) u(k, L+1, m, c) = 0.0f;
        if (l == 1) u(k, 0,   m, c) = 0.0f;

        if (k == 1) u(0,   l, m, c) = 0.0f;
        if (k == K) u(K+1, l, m, c) = 0.0f;

        if (m == M) u(k, l, M+1, c) = 0.0f;
        if (m == 1) u(k, l, 0,   c) = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Reconstrucción escalar de un campo final
// -----------------------------------------------------------------------------
void reconstruct_scalar_field(const TensorHost3D<float,8>& h_u,
                              TensorHost3D<float,1>& h_uc,
                              int K, int L, int M,
                              float a, float c0, float e0,
                              float dx, float dy, float dz,
                              std::vector<float>& volFloat,
                              float& vmin, float& vmax)


{
    const int NX = K;
    const int NY = L;
    const int NZ = M;

    auto idx3D = [NY, NZ](int k, int l, int m) {
        return (size_t)k * NY * NZ + (size_t)l * NZ + (size_t)m;
    };

    float xc,yc,zc;
    float xkl12,xkp12;
    float yll12,ylp12;
    float zml12,zmp12;

    vmin = std::numeric_limits<float>::max();
    vmax = std::numeric_limits<float>::lowest();

    for (int k = 0; k < NX; ++k)
    for (int l = 0; l < NY; ++l)
    for (int m = 0; m < NZ; ++m) {
        xkl12 = a + dx * k;
        xkp12 = a + dx * (k + 1);
        yll12 = c0 + dy * l;
        ylp12 = c0 + dy * (l + 1);
        zml12 = e0 + dz * m;
        zmp12 = e0 + dz * (m + 1);

        xc = 0.5f * (xkl12 + xkp12);
        yc = 0.5f * (yll12 + ylp12);
        zc = 0.5f * (zml12 + zmp12);

        const int kk = k + 1;
        const int ll = l + 1;
        const int mm = m + 1;

        float val =
            h_u(kk,ll,mm,0)*phi0(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,1)*phi1(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,2)*phi2(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,3)*phi3(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,4)*phi4(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,5)*phi5(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,6)*phi6(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12) +
            h_u(kk,ll,mm,7)*phi7(xc,yc,zc,xkl12,xkp12,yll12,ylp12,zml12,zmp12);

        h_uc(k,l,m) = val;
        size_t id = idx3D(k,l,m);
        volFloat[id] = val;

        vmin = std::min(vmin, val);
        vmax = std::max(vmax, val);
    }
}

// -----------------------------------------------------------------------------
// Escritura diferida: se hace después de procesar todas las deltas
// -----------------------------------------------------------------------------
void write_all_outputs(const std::vector<std::vector<float>>& allFields,
                       const std::vector<DeltaPoint>& deltas,
                       const TensorHost3D<float,1>& h_difCoeff,
                       int K, int L, int M,
                       float a, float c0, float e0,
                       float dx, float dy, float dz,
                       int sgStep,
                       const std::string& outputDir,
                       const std::string& runName)
{
    const int NX = K;
    const int NY = L;
    const int NZ = M;

    const int k_mid = (K > 0) ? K/2 : 0;
    const int l_mid = (L > 0) ? L/2 : 0;
    const int m_mid = (M > 0) ? M/2 : 0;

    auto idx3D = [NY, NZ](int k, int l, int m) {
        return (size_t)k * NY * NZ + (size_t)l * NZ + (size_t)m;
    };

    std::vector<unsigned char> maskRaw(NX * NY * NZ, 0);
    for (int k = 0; k < NX; ++k)
    for (int l = 0; l < NY; ++l)
    for (int m = 0; m < NZ; ++m) {
        size_t id = idx3D(k,l,m);
        float dval = h_difCoeff(k+1, l+1, m+1);
        maskRaw[id] = (dval < 0.5f) ? 255 : 0;
    }

    const std::string nraw_mask =
        make_mask_output_name(outputDir, runName, K, L, M);

    std::ofstream fm(nraw_mask.c_str(), std::ios::binary);
    fm.write(reinterpret_cast<const char*>(maskRaw.data()), maskRaw.size());
    fm.close();

    std::cout << "RAW mask saved to: " << nraw_mask << std::endl;

    for (size_t idelta = 0; idelta < allFields.size(); ++idelta) {
        const DeltaOutputPaths paths =
            make_delta_output_paths(outputDir, runName, idelta,
                                    deltas[idelta].i, deltas[idelta].j, deltas[idelta].k,
                                    K, L, M);

        const std::string& nfile   = paths.field;
        const std::string& nfile2  = paths.graphic;
        const std::string& ncut_xy = paths.cutXY;
        const std::string& ncut_yz = paths.cutYZ;
        const std::string& ncut_xz = paths.cutXZ;
        const std::string& nraw_diff = paths.rawDiffusion;
        const std::string& nmeta = paths.metadata;

        std::ofstream fout(nfile.c_str());
        std::ofstream gfout(nfile2.c_str());
        std::ofstream fcut_xy(ncut_xy.c_str());
        std::ofstream fcut_yz(ncut_yz.c_str());
        std::ofstream fcut_xz(ncut_xz.c_str());

        fout    << std::scientific << std::setprecision(8);
        gfout   << std::scientific << std::setprecision(8);
        fcut_xy << std::scientific << std::setprecision(8);
        fcut_yz << std::scientific << std::setprecision(8);
        fcut_xz << std::scientific << std::setprecision(8);

        float vmin = std::numeric_limits<float>::max();
        float vmax = std::numeric_limits<float>::lowest();
        for (size_t p = 0; p < allFields[idelta].size(); ++p) {
            vmin = std::min(vmin, allFields[idelta][p]);
            vmax = std::max(vmax, allFields[idelta][p]);
        }

        float denom = vmax - vmin;
        if (denom < 1e-20f) denom = 1.0f;

        std::vector<unsigned char> volRaw(NX * NY * NZ, 0);

        for (int k = 0; k < NX; ++k)
        for (int l = 0; l < NY; ++l)
        for (int m = 0; m < NZ; ++m) {
            float xkl12 = a + dx * k;
            float xkp12 = a + dx * (k + 1);
            float yll12 = c0 + dy * l;
            float ylp12 = c0 + dy * (l + 1);
            float zml12 = e0 + dz * m;
            float zmp12 = e0 + dz * (m + 1);

            float xc = 0.5f * (xkl12 + xkp12);
            float yc = 0.5f * (yll12 + ylp12);
            float zc = 0.5f * (zml12 + zmp12);

            size_t id = idx3D(k,l,m);
            float val = allFields[idelta][id];

            fout << xc << " " << yc << " " << zc << " " << val << "\n";
            if (k % sgStep == 0 && l % sgStep == 0 && m % sgStep == 0)
                gfout << xc << " " << yc << " " << zc << " " << val << "\n";

            if (m == m_mid) fcut_xy << xc << " " << yc << " " << zc << " " << val << "\n";
            if (k == k_mid) fcut_yz << xc << " " << yc << " " << zc << " " << val << "\n";
            if (l == l_mid) fcut_xz << xc << " " << yc << " " << zc << " " << val << "\n";

            float vn = (val - vmin) / denom;
            vn = std::max(0.0f, std::min(1.0f, vn));
            volRaw[id] = static_cast<unsigned char>(255.0f * vn);
        }

        fout.close();
        gfout.close();
        fcut_xy.close();
        fcut_yz.close();
        fcut_xz.close();

        std::ofstream fb(nraw_diff.c_str(), std::ios::binary);
        fb.write(reinterpret_cast<const char*>(volRaw.data()), volRaw.size());
        fb.close();

        std::ofstream meta(nmeta.c_str());
        meta << "delta_index=" << idelta << "\n";
        meta << "delta_ijk=" << deltas[idelta].i << " " << deltas[idelta].j << " " << deltas[idelta].k << "\n";
        meta << "diffusion_raw=" << nraw_diff << "\n";
        meta << "mask_raw=" << nraw_mask << "\n";
        meta << "NX=" << NX << "\n";
        meta << "NY=" << NY << "\n";
        meta << "NZ=" << NZ << "\n";
        meta << "vmin=" << vmin << "\n";
        meta << "vmax=" << vmax << "\n";
        meta << "format=uint8\n";
        meta << "mask_convention=255_axon_0_extracellular\n";
        meta.close();

        std::cout << "Saved delta " << idelta
                  << " -> (" << deltas[idelta].i << ","
                  << deltas[idelta].j << ","
                  << deltas[idelta].k << ")\n";
    }
}

// -----------------------------------------------------------------------------
// main
// -----------------------------------------------------------------------------
int main(int argc, char** argv)
{
    float a = -1.0f, b = 1.0f;
    float c0 = -1.0f, d = 1.0f;
    float e0 = -1.0f, f0 = 1.0f;

    int K = 30, L = 30, M = 30;

    float diffCoef = 1.0f;
    float T = 0.08f;
    float alpha = 0.01f;
    int sgStep = 5;
    bool graph = false;
    bool momentsOnly = false;

    std::string difCoeffFile = "";
    std::string deltaFile = "deltas_extracellular_ijk_100-2.dat";
    std::string outputDir = "../data";
    std::string outputFile = "";
    std::string runName = "";
    bool outputDirExplicit = false;
    bool overwrite = false;

    auto need_value = [&](int i) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "Error: missing value for %s\n", argv[i]);
            std::exit(1);
        }
    };

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            std::printf(
                "Usage:\n"
                " %s [options]\n\n"
                "Options:\n"
                " --bounds a b c d e f\n"
                " --grid K L M\n"
                " --a VAL --b VAL --c VAL --d VAL --e VAL --f VAL\n"
                " --K VAL --L VAL --M VAL\n"
                " --diff VAL (alias --nu VAL)\n"
                " --T VAL\n"
                " --alpha VAL\n"
                " --gStep VAL\n"
                " --difCoeff FILE\n"
                " --deltas FILE\n"
                " --output FILE      CSV exacto de momentos\n"
                " --output-dir DIR   Directorio para campos, RAW y metadatos\n"
                " --run-name NAME    Prefijo de las salidas (por defecto: nombre de deltas)\n"
                " --overwrite        Permite reemplazar salidas existentes\n"
                " --moments-only       Omite reconstruccion y archivos volumetricos\n"
                " --graph | --no-graph\n",
                argv[0]
            );
            return 0;
        }

        if (arg == "--bounds") {
            if (i + 6 >= argc) { std::fprintf(stderr, "Error: --bounds requires 6 values\n"); return 1; }
            a  = std::atof(argv[++i]);
            b  = std::atof(argv[++i]);
            c0 = std::atof(argv[++i]);
            d  = std::atof(argv[++i]);
            e0 = std::atof(argv[++i]);
            f0 = std::atof(argv[++i]);
            continue;
        }

        if (arg == "--grid") {
            if (i + 3 >= argc) { std::fprintf(stderr, "Error: --grid requires 3 values\n"); return 1; }
            K = std::atoi(argv[++i]);
            L = std::atoi(argv[++i]);
            M = std::atoi(argv[++i]);
            continue;
        }

        if (arg == "--a") { need_value(i); a = std::atof(argv[++i]); continue; }
        if (arg == "--b") { need_value(i); b = std::atof(argv[++i]); continue; }
        if (arg == "--c") { need_value(i); c0 = std::atof(argv[++i]); continue; }
        if (arg == "--d") { need_value(i); d = std::atof(argv[++i]); continue; }
        if (arg == "--e") { need_value(i); e0 = std::atof(argv[++i]); continue; }
        if (arg == "--f") { need_value(i); f0 = std::atof(argv[++i]); continue; }

        if (arg == "--K") { need_value(i); K = std::atoi(argv[++i]); continue; }
        if (arg == "--L") { need_value(i); L = std::atoi(argv[++i]); continue; }
        if (arg == "--M") { need_value(i); M = std::atoi(argv[++i]); continue; }

        if (arg == "--diff" || arg == "--nu") { need_value(i); diffCoef = std::atof(argv[++i]); continue; }
        if (arg == "--T") { need_value(i); T = std::atof(argv[++i]); continue; }
        if (arg == "--alpha") { need_value(i); alpha = std::atof(argv[++i]); continue; }
        if (arg == "--gStep" || arg == "--gstep") { need_value(i); sgStep = std::atoi(argv[++i]); continue; }

        if (arg == "--difCoeff" || arg == "--difcoeff") { need_value(i); difCoeffFile = argv[++i]; continue; }
        if (arg == "--deltas") { need_value(i); deltaFile = argv[++i]; continue; }
        if (arg == "--output" || arg == "-o") { need_value(i); outputFile = argv[++i]; continue; }
        if (arg == "--output-dir") { need_value(i); outputDir = argv[++i]; outputDirExplicit = true; continue; }
        if (arg == "--run-name") { need_value(i); runName = argv[++i]; continue; }
        if (arg == "--overwrite") { overwrite = true; continue; }
        if (arg == "--moments-only") { momentsOnly = true; graph = false; continue; }

        if (arg == "--graph") { graph = true; continue; }
        if (arg == "--no-graph") { graph = false; continue; }

        std::fprintf(stderr, "Warning: unrecognized argument '%s'\n", arg.c_str());
    }

    if (!outputFile.empty() && !outputDirExplicit)
        outputDir = path_dirname(outputFile);

    if (runName.empty()) {
        const std::string sourceName = outputFile.empty()
            ? strip_extension(path_basename(deltaFile))
            : strip_extension(path_basename(outputFile));
        runName = sanitize_run_name(sourceName);
    } else {
        runName = sanitize_run_name(runName);
    }

    if (!ensure_directory_recursive(outputDir))
        return EXIT_FAILURE;

    if (!outputFile.empty()) {
        const std::string outputParent = path_dirname(outputFile);
        if (!ensure_directory_recursive(outputParent))
            return EXIT_FAILURE;
    }

    get_difCoeff_size(difCoeffFile, K, L, M);

    if (K <= 0 || L <= 0 || M <= 0) {
        std::cerr << "Error: dimensiones invalidas: "
                  << "K=" << K << ", L=" << L << ", M=" << M << std::endl;
        return EXIT_FAILURE;
    }

    if (!(T > 0.0f)) {
        std::cerr << "Error: T debe ser mayor que cero.\n";
        return EXIT_FAILURE;
    }

    if (!(diffCoef > 0.0f)) {
        std::cerr << "Error: diffCoef debe ser mayor que cero.\n";
        return EXIT_FAILURE;
    }

    if (!(alpha > 0.0f)) {
        std::cerr << "Error: alpha debe ser mayor que cero.\n";
        return EXIT_FAILURE;
    }

    if (sgStep <= 0) {
        std::cerr << "Warning: sgStep <= 0; se ajusta a 1" << std::endl;
        sgStep = 1;
    }

    std::printf("a=%f, b=%f\n", a, b);
    std::printf("c=%f, d=%f\n", c0, d);
    std::printf("e=%f, f=%f\n", e0, f0);
    std::printf("K=%d, L=%d, M=%d\n", K, L, M);
    std::printf("diffCoef=%f, T=%f, alpha=%f\n", diffCoef, T, alpha);

    float dx = (b-a)/K, dy = (d-c0)/L, dz = (f0-e0)/M;

    // Amplitud de la delta numérica para que su masa integrada inicial sea 1.
    // Para una celda Q1 rectangular con los 8 grados de libertad iguales a A:
    // M(0) = dx*dy*dz*A. Por tanto, A = 1/(dx*dy*dz).
    const double cellVolume =
        static_cast<double>(dx) * static_cast<double>(dy) * static_cast<double>(dz);
    const float sourceValue = static_cast<float>(1.0 / cellVolume);

    float dt_est = (alpha/diffCoef)*(dx*dx + dy*dy + dz*dz);
    int nSteps = std::ceil(T / dt_est);
    float dt = T / nSteps;

    std::printf("dx=%f, dy=%f, dz=%f\n", dx, dy, dz);
    std::printf("cellVolume=%.12e, sourceValue=%.12e\n",
                cellVolume, static_cast<double>(sourceValue));
    std::printf("dt_est=%.10f, dt=%.10f, nSteps=%d, T_real=%.10f\n",
                dt_est, dt, nSteps, nSteps*dt);

    if (outputFile.empty())
        outputFile = make_moments_summary_name(outputDir, runName, K, L, M, T);

    std::cout << "[output] Run name   : " << runName << "\n";
    std::cout << "[output] Directory  : " << outputDir << "\n";
    std::cout << "[output] Summary CSV: " << outputFile << "\n";
    std::cout << "[output] Overwrite  : " << (overwrite ? "ON" : "OFF") << "\n";
    std::cout << "[output] Moments only: " << (momentsOnly ? "ON" : "OFF") << "\n";
    std::cout << "[operator] E/W -> k (x), N/S -> l (y), T/B -> m (z)\n";

    TensorDev3D<float,8> d_u(K+2,L+2,M+2);
    TensorDev3D<float,8> d_q0(K+2,L+2,M+2);
    TensorDev3D<float,8> d_q1(K+2,L+2,M+2);
    TensorDev3D<float,8> d_q2(K+2,L+2,M+2);
    TensorDev3D<float,8> d_f(K+2,L+2,M+2);
    TensorDev3D<float,1> d_difCoeff(K+2,L+2,M+2);

    TensorHost3D<float,8> h_u(K+2,L+2,M+2);
    TensorHost3D<float,1> h_difCoeff(K+2,L+2,M+2);
    TensorHost3D<float,1> h_uc(K,L,M);

    dim3 grid, block;
    const std::size_t N = (std::size_t)K*L*M;
    launch_1d_config(N, grid, block, 256);

    load_difCoeff(difCoeffFile, h_difCoeff, K, L, M);
    fill_difCoeff_ghosts(h_difCoeff, K, L, M);
    d_difCoeff.upload(h_difCoeff);

    std::vector<DeltaPoint> deltas = load_deltas(deltaFile, K, L, M);

    for (std::size_t n = 0; n < deltas.size(); ++n) {
        const DeltaPoint& p = deltas[n];
        if (h_difCoeff(p.i + 1, p.j + 1, p.k + 1) <= 0.0f) {
            std::cerr << "Error: delta " << n << " en ("
                      << p.i << "," << p.j << "," << p.k
                      << ") pertenece al axon o tiene difCoeff <= 0.\n";
            return EXIT_FAILURE;
        }
    }

    if (!overwrite) {
        std::vector<std::string> plannedOutputs;
        plannedOutputs.push_back(outputFile);

        if (!momentsOnly) {
            plannedOutputs.push_back(make_mask_output_name(outputDir, runName, K, L, M));

            for (std::size_t n = 0; n < deltas.size(); ++n) {
                const DeltaOutputPaths paths =
                    make_delta_output_paths(outputDir, runName, n,
                                            deltas[n].i, deltas[n].j, deltas[n].k,
                                            K, L, M);
                plannedOutputs.push_back(paths.field);
                plannedOutputs.push_back(paths.graphic);
                plannedOutputs.push_back(paths.cutXY);
                plannedOutputs.push_back(paths.cutYZ);
                plannedOutputs.push_back(paths.cutXZ);
                plannedOutputs.push_back(paths.rawDiffusion);
                plannedOutputs.push_back(paths.metadata);
            }
        }

        for (std::size_t n = 0; n < plannedOutputs.size(); ++n) {
            if (file_exists(plannedOutputs[n])) {
                std::cerr << "Error: la salida ya existe: " << plannedOutputs[n] << "\n"
                          << "Use otro --output/--run-name o agregue --overwrite.\n";
                return EXIT_FAILURE;
            }
        }
    }

    const int NX = K;
    const int NY = L;
    const int NZ = M;

    std::vector<std::vector<float>> allFields;
    allFields.reserve(deltas.size());

    std::vector<DeltaMomentResult> momentResults;
    momentResults.reserve(deltas.size());

    clock_t cpu_startTime = clock();
    
    const size_t nCellsGhost = static_cast<size_t>(K + 2) * (L + 2) * (M + 2);
    const size_t bytesVec8   = nCellsGhost * 8 * sizeof(float);
    const size_t bytesScalar = nCellsGhost * sizeof(float);

    
    for (size_t idelta = 0; idelta < deltas.size(); ++idelta) {
        const DeltaPoint& p = deltas[idelta];

        CUDA_CHECK(cudaMemset(d_u.data(),  0, bytesVec8));
        CUDA_CHECK(cudaMemset(d_q0.data(), 0, bytesVec8));
        CUDA_CHECK(cudaMemset(d_q1.data(), 0, bytesVec8));
        CUDA_CHECK(cudaMemset(d_q2.data(), 0, bytesVec8));
        CUDA_CHECK(cudaMemset(d_f.data(),  0, bytesVec8));

        
        // CUDA_CHECK(cudaMemset(d_u.data(),  0, d_u.bytes()));
        // CUDA_CHECK(cudaMemset(d_q0.data(), 0, d_q0.bytes()));
        // CUDA_CHECK(cudaMemset(d_q1.data(), 0, d_q1.bytes()));
        // CUDA_CHECK(cudaMemset(d_q2.data(), 0, d_q2.bytes()));
        // CUDA_CHECK(cudaMemset(d_f.data(),  0, d_f.bytes()));

        init_uklm_delta<<<grid, block>>>(
            d_u.view(), K, L, M, p.i, p.j, p.k, sourceValue);
        cudaGetLastError();
        cudaDeviceSynchronize();

        const Moments10 initialMoments = compute_moments_cuda(
            d_u.view(), d_difCoeff.view(),
            K, L, M, a, c0, e0, dx, dy, dz);
        const CovarianceData initialCov =
            covariance_from_moments(initialMoments);

        for (int t = 0; t < nSteps; t++) {
            kernel_boundary_conditions<<<grid, block>>>(d_u.view(),K,L,M);
            cudaGetLastError();
            cudaDeviceSynchronize();

            kernel_q<<<grid, block>>>(d_u.view(), d_q0.view(), d_q1.view(), d_q2.view(),
                                      K,L,M,dx,dy,dz);
            cudaGetLastError();
            cudaDeviceSynchronize();

            kernel_rhsf<<<grid, block>>>(d_q0.view(),d_q1.view(),d_q2.view(),
                                         d_f.view(),K,L,M,dx,dy,dz,d_difCoeff.view());



            cudaGetLastError();
            cudaDeviceSynchronize();

            kernel_euler<<<grid, block>>>(d_f.view(),d_u.view(),K,L,M,dt);
            cudaGetLastError();
            cudaDeviceSynchronize();
        }

        const Moments10 finalMoments = compute_moments_cuda(
            d_u.view(), d_difCoeff.view(),
            K, L, M, a, c0, e0, dx, dy, dz);
        const CovarianceData finalCov =
            covariance_from_moments(finalMoments);

        const DeltaMomentResult momentResult =
            build_delta_moment_result(initialCov, finalCov, T);
        momentResults.push_back(momentResult);
        print_delta_moment_result(idelta, p, momentResult);

        if (!momentsOnly) {
            d_u.download(h_u);

            std::vector<float> volFloat(NX * NY * NZ, 0.0f);
            float vmin, vmax;
            reconstruct_scalar_field(
                h_u, h_uc, K, L, M,
                a, c0, e0, dx, dy, dz,
                volFloat, vmin, vmax);
            allFields.push_back(std::move(volFloat));
        }

        std::cout << "[delta " << idelta << "] procesada en ("
                  << p.i << "," << p.j << "," << p.k << ")" << std::endl;
    }

    clock_t cpu_endTime = clock();
    double cpu_ElapsedTime = double(cpu_endTime - cpu_startTime) / CLOCKS_PER_SEC;

    std::cout << "----------------------------------------------\n";
    std::cout << "Execution completed in " << cpu_ElapsedTime << " s ("
              << cpu_ElapsedTime * 1000.0 << " ms)\n";
    std::cout << "Average per delta: "
              << (cpu_ElapsedTime / deltas.size()) << " s/delta\n";
    std::cout << "Average per step-delta: "
              << (cpu_ElapsedTime / (deltas.size() * nSteps)) * 1000.0
              << " ms/(step*delta)\n";
    std::cout << "----------------------------------------------\n";

    save_delta_moment_results(deltas, momentResults, K, L, M, T, outputFile);

    if (!momentsOnly) {
        write_all_outputs(allFields, deltas, h_difCoeff, K, L, M,
                          a, c0, e0, dx, dy, dz, sgStep,
                          outputDir, runName);
    }

    if (graph && !allFields.empty()) {
        const DeltaOutputPaths firstPaths =
            make_delta_output_paths(outputDir, runName, 0,
                                    deltas[0].i, deltas[0].j, deltas[0].k,
                                    K, L, M);
        const std::string firstGraphic = firstPaths.graphic;
        const std::string firstXY      = firstPaths.cutXY;
        const std::string firstYZ      = firstPaths.cutYZ;
        const std::string firstXZ      = firstPaths.cutXZ;

        GNUplot plotter0;
        GNUplot plotter1;
        GNUplot plotter2;
        GNUplot plotter3;

        std::string s;
        int pause;

        s = "splot '"+ firstGraphic +"' using 1:2:3:4 with points lt palette lw 5";
        plotter0(s.c_str()); pause = cin.get();

        s = "splot '"+ firstXY +"' using 1:2:3:4 with points lt palette lw 4";
        plotter1(s.c_str()); pause = cin.get();

        s = "splot '"+ firstYZ +"' using 1:2:3:4 with points lt palette lw 4";
        plotter2(s.c_str()); pause = cin.get();

        s = "splot '"+ firstXZ +"' using 1:2:3:4 with points lt palette lw 4";
        plotter3(s.c_str()); pause = cin.get();
    }

    return 0;
}



