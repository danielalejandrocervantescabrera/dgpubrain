// Tensor.hpp
#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cstring>

// ===============================
// Helpers de verificación CUDA
// ===============================
#ifndef CUDA_CHECK
#define CUDA_CHECK(expr) do {                                          \
  cudaError_t __err = (expr);                                          \
  if (__err != cudaSuccess) {                                          \
    throw std::runtime_error(std::string("CUDA error: ") +             \
      cudaGetErrorString(__err) + " at " + __FILE__ + ":" +            \
      std::to_string(__LINE__));                                       \
  }                                                                    \
} while(0)
#endif

// ===============================
// TensorView3D: vista para device
// ===============================
template <typename T, int C>
struct TensorView3D {
  T*  ptr;     // device pointer
  int K, L, M; // dimensiones (K: x, L: y, M: z)
  __host__ __device__ inline
  std::size_t idx(int k, int l, int m, int c=0) const {
    // Layout: (((k*L)+l)*M + m)*C + c
    return ( ( (std::size_t)k * L + l ) * M + m ) * C + c;
  }
  __host__ __device__ inline
  T& operator()(int k, int l, int m, int c=0) {
    return ptr[idx(k,l,m,c)];
  }
  __host__ __device__ inline
  const T& operator()(int k, int l, int m, int c=0) const {
    return ptr[idx(k,l,m,c)];
  }
  __host__ __device__ inline int channels() const { return C; }
};

// ======================================================
// TensorHost3D: contenedor en host con copia a/from GPU
// ======================================================
template <typename T, int C>
class TensorHost3D {
public:
  TensorHost3D() : K_(0), L_(0), M_(0) {}
  TensorHost3D(int K, int L, int M) { resize(K,L,M); }

  void resize(int K, int L, int M) {
    K_ = K; L_ = L; M_ = M;
    data_.assign((std::size_t)K_*L_*M_*C, T{});
  }

  inline T* data() { return data_.data(); }
  inline const T* data() const { return data_.data(); }

  inline T& operator()(int k,int l,int m,int c=0) {
    return data_[idx(k,l,m,c)];
  }
  inline const T& operator()(int k,int l,int m,int c=0) const {
    return data_[idx(k,l,m,c)];
  }

  inline std::size_t size() const { return data_.size(); }
  inline int K() const { return K_; }
  inline int L() const { return L_; }
  inline int M() const { return M_; }
  static constexpr int Cc() { return C; }

  // Upload/Download helpers
  void upload_to(T* dptr) const {
    cudaMemcpy(dptr, data(), sizeof(T)*size(), cudaMemcpyHostToDevice);
  }
  void download_from(const T* dptr) {
    cudaMemcpy(data(), dptr, sizeof(T)*size(), cudaMemcpyDeviceToHost);
  }

private:
  inline std::size_t idx(int k,int l,int m,int c=0) const {
    return ( ( (std::size_t)k * L_ + l ) * M_ + m ) * C + c;
  }

  int K_{0}, L_{0}, M_{0};
  std::vector<T> data_;
};

// ==========================================
// TensorDev3D: contenedor de DEVICE (GPU)
// ==========================================
template <typename T, int C>
class TensorDev3D {
public:
  TensorDev3D() : K_(0),L_(0),M_(0), dptr_(nullptr) {}

  TensorDev3D(int K, int L, int M) : TensorDev3D() {
    allocate(K,L,M);
  }

  ~TensorDev3D() { release(); }

  void allocate(int K, int L, int M) {
    release();
    K_ = K; L_ = L; M_ = M;
    std::size_t bytes = bytes_size();
    cudaMalloc((void**)&dptr_, bytes);
    cudaMemset(dptr_, 0, bytes);
  }

  void release() {
    if (dptr_) { cudaFree(dptr_); dptr_ = nullptr; }
    K_ = L_ = M_ = 0;
  }

  inline T* data() { return dptr_; }
  inline const T* data() const { return dptr_; }

  inline std::size_t size() const {
    return (std::size_t)K_ * L_ * M_ * C;
  }
  inline std::size_t bytes_size() const { return sizeof(T)*size(); }

  inline int K() const { return K_; }
  inline int L() const { return L_; }
  inline int M() const { return M_; }
  static constexpr int Cc() { return C; }

  TensorView3D<T,C> view() {
    TensorView3D<T,C> v { dptr_, K_, L_, M_ };
    return v;
  }
  TensorView3D<const T,C> cview() const {
    TensorView3D<const T,C> v { dptr_, K_, L_, M_ };
    return v;
  }

  // Copias host<->device
  void upload(const TensorHost3D<T,C>& h) {
    if (h.K()!=K_ || h.L()!=L_ || h.M()!=M_) {
      throw std::runtime_error("Dimension mismatch in upload()");
    }
    cudaMemcpy(dptr_, h.data(), bytes_size(), cudaMemcpyHostToDevice);
  }

  void download(TensorHost3D<T,C>& h) const {
    if (h.K()!=K_ || h.L()!=L_ || h.M()!=M_) {
      h.resize(K_,L_,M_);
    }
    cudaMemcpy(h.data(), dptr_, bytes_size(), cudaMemcpyDeviceToHost);
  }

private:
  int K_, L_, M_;
  T* dptr_;
};

// =========================
// Lanzamiento 1D auxiliar
// =========================
inline void launch_1d_config(std::size_t N, dim3& grid, dim3& block, int blockSize=256) {
  block = dim3(blockSize,1,1);
  std::size_t g = (N + blockSize - 1) / blockSize;
  if (g == 0) g = 1;
  grid = dim3((unsigned)g,1,1);
}
