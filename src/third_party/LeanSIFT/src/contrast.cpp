// LeanSift - fast SIFT feature extraction
// SPDX-License-Identifier: BSD-2-Clause
//
// The Gaussian window is large (63 pixels for a 26 MP image), but the local
// mean and standard deviation are smooth, so they are computed on a grid of
// k x k pixel cells and interpolated:
//
//   1. average f and f^2 over the cells, including cells beyond the image
//      border (reflected without repeating the border pixel), and blur each
//      row of cells along x;
//   2. blur along y; this gives the mean and standard deviation per cell;
//   3. interpolate both linearly and apply the gain to every pixel.
//
// On smooth surfaces the variance is tiny compared to f^2. Nothing cancels in
// single precision: the pixels of a cell column are summed as differences from
// the first one, and everything on the grid is in double precision. Every row
// of a step is computed from scratch, without running sums, so results do not
// depend on how rows are divided among threads.

#include "contrast.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <new>

#include "hwy/aligned_allocator.h"

namespace lsift::detail {
namespace {

// Index in [0, n) of pixel i of the image extended by reflection about the
// centres of its border pixels.
int Reflect(int i, int n) {
  if (n == 1) return 0;
  const int period = 2 * (n - 1);
  i %= period;
  if (i < 0) i += period;
  return i < n ? i : period - i;
}

// Aligned memory of the calling thread, kept for later images.
float* Scratch(std::size_t floats) {
  thread_local hwy::AlignedFreeUniquePtr<float[]> mem;
  thread_local std::size_t capacity = 0;
  if (floats > capacity) {
    mem = hwy::AllocateAligned<float>(floats);
    if (!mem) {
      capacity = 0;
      throw std::bad_alloc();
    }
    capacity = floats;
  }
  return mem.get();
}

// The position of pixel i among the cell centres, where node 0 is the cell
// before the image: node + weight = (i + 1/2) / k + 1/2.
int NodeOf(int i, int k) { return (2 * i + 1 + k) / (2 * k); }
float WeightOf(int i, int k) {
  return static_cast<float>((2 * i + 1 + k) % (2 * k)) / static_cast<float>(2 * k);
}

}  // namespace

int ContrastSigma(const Params& params, int width, int height) {
  return static_cast<int>(params.contrast_window_size * std::max(width, height)) | 1;
}

int ContrastCellSize(int sigma) { return std::max(1, sigma / 8); }

void ContrastNormalizer::Run(const ImageView& image, const Params& params, Executor& exec, const Plane& out) {
  const int W = image.width, H = image.height;
  const int sigma = ContrastSigma(params, W, H);
  const int k = ContrastCellSize(sigma);

  // Averaging over a cell and interpolating linearly blur as well, with
  // variances (k^2 - 1) / 12 and (k^2 - 1) / 6; the Gaussian does the rest.
  const double cell_sigma = std::sqrt(static_cast<double>(sigma) * sigma - (static_cast<double>(k) * k - 1) / 4) / k;
  const int r = static_cast<int>(std::ceil(4 * cell_sigma));
  std::vector<double> kernel(static_cast<std::size_t>(r) + 1);
  double sum = 0;
  for (int j = 0; j <= r; ++j) {
    kernel[j] = std::exp(-0.5 * (j / cell_sigma) * (j / cell_sigma));
    sum += j == 0 ? kernel[j] : 2 * kernel[j];
  }
  for (double& c : kernel) c /= sum;

  // Nodes are the cells of the image and one more on each side; the blur
  // needs r more cells around them.
  const int nodes_x = (W + k - 1) / k + 2, nodes_y = (H + k - 1) / k + 2;
  const int cells_x = nodes_x + 2 * r, cells_y = nodes_y + 2 * r;
  const std::size_t node_row = 2 * static_cast<std::size_t>(nodes_x);  // means, then the second value
  rows_.resize(node_row * cells_y);
  nodes_.resize(node_row * nodes_y);
  const std::ptrdiff_t padded = static_cast<std::ptrdiff_t>(W + kPlaneAlign - 1) / kPlaneAlign * kPlaneAlign;

  auto for_rows = [&](int n, int pixels_per_row, auto&& f) {
    const std::size_t grain = static_cast<std::size_t>(std::max(1, (1 << 16) / std::max(1, pixels_per_row)));
    exec.parallel_for(static_cast<std::size_t>(n), grain,
                      [&](std::size_t b, std::size_t e) { f(static_cast<int>(b), static_cast<int>(e)); });
  };

  // Step 1.
  const int cell_row_pixels = static_cast<int>(std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(W) * k, 1 << 16));
  for_rows(cells_y, cell_row_pixels, [&](int c0, int c1) {
    float* first = Scratch(4 * static_cast<std::size_t>(padded));
    float* row = first + padded;
    float* s1 = row + padded;  // per column: sums of d = f - first and of d^2
    float* s2 = s1 + padded;
    std::vector<double> cells(2 * static_cast<std::size_t>(cells_x));
    double* mean = cells.data();
    double* square = mean + cells_x;
    // Plane with stride 0: every row is converted to the same memory.
    auto load = [&](int y, float* to) {
      y = Reflect(y, H);
      ConvertRows(image, Plane{to, W, H, 0}, y, y + 1);
    };
    const double scale = 1.0 / (static_cast<double>(k) * k);
    for (int cy = c0; cy < c1; ++cy) {
      const int y0 = (cy - r - 1) * k;
      load(y0, first);
      std::fill(s1, s1 + 2 * padded, 0.0f);
      for (int y = y0 + 1; y < y0 + k; ++y) {
        load(y, row);
        AccumulateMoments(row, first, W, s1, s2);
      }
      for (int cx = 0; cx < cells_x; ++cx) {
        const int x0 = (cx - r - 1) * k;
        const bool inside = x0 >= 0 && x0 + k <= W;
        double m = 0, q = 0;
        for (int i = x0; i < x0 + k; ++i) {
          const int x = inside ? i : Reflect(i, W);
          const double f = first[x], a = s1[x];
          m += k * f + a;
          q += f * (k * f + 2 * a) + s2[x];
        }
        mean[cx] = m * scale;
        square[cx] = q * scale;
      }
      double* blurred = rows_.data() + node_row * cy;
      ConvolveSymmetric(mean + r, 1, kernel.data(), r, nodes_x, blurred);
      ConvolveSymmetric(square + r, 1, kernel.data(), r, nodes_x, blurred + nodes_x);
    }
  });

  // Step 2.
  for_rows(nodes_y, 2 * nodes_x * (r + 1), [&](int n0, int n1) {
    std::vector<double> moments(node_row);
    for (int n = n0; n < n1; ++n) {
      ConvolveSymmetric(rows_.data() + node_row * (n + r), static_cast<std::ptrdiff_t>(node_row), kernel.data(), r,
                        static_cast<int>(node_row), moments.data());
      float* node = nodes_.data() + node_row * n;
      for (int x = 0; x < nodes_x; ++x) {
        const double m = moments[x], variance = moments[nodes_x + x] - m * m;
        node[x] = static_cast<float>(m);
        node[nodes_x + x] = static_cast<float>(std::sqrt(std::max(variance, 0.0)));
      }
    }
  });

  // Step 3.
  weight_.resize(static_cast<std::size_t>(W));
  for (int x = 0; x < W; ++x) weight_[x] = WeightOf(x, k);
  ContrastGain gain;
  gain.target = static_cast<float>(params.contrast_target_stddev);
  gain.epsilon = static_cast<float>(kContrastEpsilon);
  gain.max_gain = static_cast<float>(params.contrast_max_gain);
  gain.center = static_cast<float>(kContrastCenter);
  for_rows(H, W, [&](int y0, int y1) {
    float* mem = Scratch(5 * static_cast<std::size_t>(padded));
    float* row = mem + 4 * padded;
    // Mean and standard deviation of the two node rows around the image row,
    // interpolated along x.
    float* above = mem;
    float* below = mem + 2 * padded;
    auto expand = [&](int n, float* to) {
      for (int part = 0; part < 2; ++part, to += padded) {
        const float* v = nodes_.data() + node_row * n + part * static_cast<std::ptrdiff_t>(nodes_x);
        if (k == 1) {  // the nodes are the pixels
          std::copy(v + 1, v + 1 + W, to);
          continue;
        }
        for (int x = 0; x < W;) {
          const int node = NodeOf(x, k);
          const int end = std::min(W, x + k - (2 * x + 1 + k) % (2 * k) / 2);
          const float a = v[node], slope = v[node + 1] - a;
          for (; x < end; ++x) to[x] = a + weight_[x] * slope;
        }
      }
    };
    int current = -1;  // node row in `above`
    for (int y = y0; y < y1; ++y) {
      const int n = NodeOf(y, k);
      if (n != current) {
        if (n == current + 1 && current >= 0) {
          std::swap(above, below);
        } else {
          expand(n, above);
        }
        expand(n + 1, below);
        current = n;
      }
      ConvertRows(image, Plane{row, W, H, 0}, y, y + 1);
      ApplyContrastRow(row, above, above + padded, below, below + padded, WeightOf(y, k), gain, W, out.row(y));
    }
  });
}

}  // namespace lsift::detail
