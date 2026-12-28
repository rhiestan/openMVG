// This file is part of OpenMVG, an Open Multiple View Geometry C++ library.

// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// The <cereal/archives> headers are special and must be included first.
#include <cereal/archives/json.hpp>

#include "openMVG/features/regions_factory_io.hpp"
#include "openMVG/image/image_container.hpp"
#include "nonFree/sift/SIFT_describer_io.hpp"

#include "testing/testing.h"

#include <cmath>
#include <memory>
#include <sstream>
#include <string>

using namespace openMVG;
using namespace openMVG::features;

namespace {

// Written by openMVG_main_ComputeFeatures -p ULTRA (called by Regard3D) before
// the setting local_contrast existed.
const char * const kOldImageDescriber = R"({
    "image_describer": {
        "polymorphic_id": 2147483649,
        "polymorphic_name": "SIFT_Image_describer",
        "ptr_wrapper": {
            "valid": 1,
            "data": {
                "params": {
                    "first_octave": -1,
                    "num_octaves": 6,
                    "num_scales": 3,
                    "edge_threshold": 10.0,
                    "peak_threshold": 0.009999999776482582,
                    "root_sift": true
                },
                "bOrientation": true
            }
        }
    },
    "regions_type": {
        "polymorphic_id": 2147483650,
        "polymorphic_name": "SIFT_Regions",
        "ptr_wrapper": {
            "valid": 1,
            "data": {
                "value0": [],
                "value1": []
            }
        }
    }
})";

// The old file with root_sift followed by the given text
std::string WithExtraParam(const std::string & text)
{
  std::string json = kOldImageDescriber;
  const std::string last = "\"root_sift\": true";
  return json.replace(json.find(last), last.size(), last + text);
}

// Loads the describer as ComputeFeatures and SfM_Localization do.
std::unique_ptr<Image_describer> LoadDescriber(const std::string & json)
{
  std::istringstream stream(json);
  cereal::JSONInputArchive archive(stream);
  std::unique_ptr<Image_describer> describer;
  archive(cereal::make_nvp("image_describer", describer));
  // What follows the describer must still be readable.
  std::unique_ptr<Regions> regions_type;
  archive(cereal::make_nvp("regions_type", regions_type));
  if (!regions_type)
    return nullptr;
  return describer;
}

std::string SaveDescriber(const std::unique_ptr<Image_describer> & describer)
{
  std::ostringstream stream;
  {
    cereal::JSONOutputArchive archive(stream);
    archive(cereal::make_nvp("image_describer", describer));
    auto regions_type = describer->Allocate();
    archive(cereal::make_nvp("regions_type", regions_type));
  }
  return stream.str();
}

const SIFT_Image_describer::Params & ParamsOf(const std::unique_ptr<Image_describer> & describer)
{
  return dynamic_cast<const SIFT_Image_describer &>(*describer).GetParams();
}

// Blobs that are too faint for the peak threshold
image::Image<unsigned char> FaintImage()
{
  image::Image<unsigned char> img(320, 240, true, 0);
  for (int y = 0; y < img.Height(); ++y)
    for (int x = 0; x < img.Width(); ++x)
      img(y, x) = static_cast<unsigned char>(std::lround(
        100. + 4. * std::sin(x * 0.4) * std::sin(y * 0.4)));
  return img;
}

} // namespace

TEST(SIFT_describer, LocalContrastIsOffByDefault)
{
  EXPECT_FALSE(SIFT_Image_describer::Params()._local_contrast);
  EXPECT_FALSE(SIFT_Image_describer::Params(-1, 6, 3, 10.f, 0.01f, true)._local_contrast);
  EXPECT_FALSE(SIFT_Image_describer().GetParams()._local_contrast);
}

TEST(SIFT_describer, PresetsKeepLocalContrast)
{
  for (const bool local_contrast : {false, true})
    for (const auto preset : {NORMAL_PRESET, HIGH_PRESET, ULTRA_PRESET})
    {
      SIFT_Image_describer::Params params;
      params._local_contrast = local_contrast;
      SIFT_Image_describer describer(params);
      EXPECT_TRUE(describer.Set_configuration_preset(preset));
      EXPECT_EQ(local_contrast, describer.GetParams()._local_contrast);
    }
}

TEST(SIFT_describer, LocalContrastIsUsed)
{
  const image::Image<unsigned char> img = FaintImage();
  SIFT_Image_describer::Params params;
  const auto without = SIFT_Image_describer(params).DescribeSIFT(img);
  params._local_contrast = true;
  const auto with = SIFT_Image_describer(params).DescribeSIFT(img);
  EXPECT_EQ(0, without->RegionCount());
  EXPECT_TRUE(with->RegionCount() > 50);

  // LeanSift's defaults are used for the other settings of the filter.
  lsift::Params expected_params;
  expected_params.first_octave = params._first_octave;
  expected_params.num_octaves = params._num_octaves;
  expected_params.levels_per_octave = params._num_scales;
  expected_params.peak_threshold = params._peak_threshold / params._num_scales;
  expected_params.edge_threshold = params._edge_threshold;
  expected_params.contrast_normalization = true;
  const lsift::Features expected = lsift::Sift(expected_params).extract(
    lsift::ImageView::gray8(img.data(), img.Width(), img.Height()));
  EXPECT_EQ(expected.size(), with->RegionCount());
}

TEST(SIFT_describer, SaveAndLoad)
{
  for (const bool local_contrast : {false, true})
    for (const bool orientation : {false, true})
    {
      SIFT_Image_describer::Params params;
      params._local_contrast = local_contrast;
      const std::unique_ptr<Image_describer> describer(
        new SIFT_Image_describer(params, orientation));
      const std::string json = SaveDescriber(describer);
      EXPECT_TRUE(json.find("\"local_contrast\"") != std::string::npos);

      const auto loaded = LoadDescriber(json);
      CHECK(loaded != nullptr);
      EXPECT_EQ(local_contrast, ParamsOf(loaded)._local_contrast);
      // Everything, bOrientation included, is as before.
      EXPECT_TRUE(json == SaveDescriber(loaded));
    }
}

TEST(SIFT_describer, LoadOldFile)
{
  const auto loaded = LoadDescriber(kOldImageDescriber);
  CHECK(loaded != nullptr);
  const SIFT_Image_describer::Params & params = ParamsOf(loaded);
  EXPECT_FALSE(params._local_contrast);
  EXPECT_EQ(-1, params._first_octave);
  EXPECT_EQ(6, params._num_octaves);
  EXPECT_EQ(3, params._num_scales);
  EXPECT_EQ(10.f, params._edge_threshold);
  EXPECT_EQ(0.01f, params._peak_threshold);
  EXPECT_TRUE(params._root_sift);
}

TEST(SIFT_describer, MissingValueResetsToFalse)
{
  SIFT_Image_describer::Params params;
  params._local_contrast = true;
  std::istringstream stream(R"({"params": {"first_octave": 0, "num_octaves": 6,
    "num_scales": 3, "edge_threshold": 10.0, "peak_threshold": 0.04, "root_sift": true}})");
  cereal::JSONInputArchive archive(stream);
  archive(cereal::make_nvp("params", params));
  EXPECT_FALSE(params._local_contrast);
}

TEST(SIFT_describer, InvalidValueIsAnError)
{
  EXPECT_TRUE(ParamsOf(LoadDescriber(WithExtraParam(", \"local_contrast\": true")))._local_contrast);
  bool thrown = false;
  try
  {
    LoadDescriber(WithExtraParam(", \"local_contrast\": \"yes\""));
  }
  catch (const cereal::Exception &)
  {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

/* ************************************************************************* */
int main() { TestResult tr; return TestRegistry::runAllTests(tr);}
/* ************************************************************************* */
