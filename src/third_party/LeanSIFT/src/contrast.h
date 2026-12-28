// LeanSift - fast SIFT feature extraction
// SPDX-License-Identifier: BSD-2-Clause
//
// Local contrast normalization (Wallis filter) of the input image. VLFeat has
// no such step; see docs/design.md for the method.

#pragma once

#include <vector>

#include "kernels.h"
#include "lsift/executor.hpp"
#include "lsift/lsift.hpp"

namespace lsift::detail {

/// Added to the local standard deviation before dividing by it.
inline constexpr double kContrastEpsilon = 1e-3 / 255.0;
/// Value that the local mean is mapped to.
inline constexpr double kContrastCenter = 127.0 / 255.0;

/// Standard deviation in pixels of the Gaussian window for this image size.
int ContrastSigma(const Params& params, int width, int height);

/// Side in pixels of the cells the image is reduced by before it is blurred.
int ContrastCellSize(int sigma);

/// Holds the buffers of the filter, for reuse across images.
class ContrastNormalizer {
public:
  /// Writes to `out` (rows 64-byte aligned and padded, size of `image`)
  ///   clamp((f - m) * min(target / (sd + epsilon), max_gain) + center, 0, 1),
  /// where m and sd are the mean and standard deviation of the image f in a
  /// Gaussian window around the pixel. Uses the contrast_* values of `params`
  /// (not the switch). `out` does not depend on the number of threads.
  void Run(const ImageView& image, const Params& params, Executor& exec, const Plane& out);

private:
  std::vector<double> rows_;   // cell rows blurred along x: mean and mean square
  std::vector<float> nodes_;   // local mean and standard deviation per cell
  std::vector<float> weight_;  // interpolation weight of each image column
};

}  // namespace lsift::detail
