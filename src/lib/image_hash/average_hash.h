/* This code is subject to the terms of the Mozilla Public License, v.2.0. http://mozilla.org/MPL/2.0/. */
#pragma once

#include "ahash_result.h"
#include "bit_extractor.h"
#include "bit_file/bitmatrix.h"
#include "cimb_translator/Cell.h"
#include "util/compiler_constants.h"

#include "intx/intx.hpp"
#include <opencv2/opencv.hpp>

#include <array>
#include <bitset>
#include <cstdint>

namespace image_hash
{
	inline uint64_t average_hash(const cv::Mat& img, uchar threshold=0)
	{
		cv::Mat gray = img;
		if (img.channels() != 1)
			cv::cvtColor(gray, gray, cv::COLOR_RGB2GRAY);
		if (gray.cols > 8 or gray.rows > 8)
			cv::resize(gray, gray, cv::Size(8, 8));

		if (threshold == 0)
			threshold = Cell(gray).mean_grayscale();

		uint64_t res = 0;
		int bitpos = gray.rows*gray.cols - 1; // ex: 8*8 - 1
		for (int i = 0; i < gray.rows; ++i)
		{
			const uchar* p = gray.ptr<uchar>(i);
			for (int j = 0; j < gray.cols; ++j, --bitpos)
				res |= (uint64_t)(p[j] > threshold) << bitpos;
		}
		return res;
	}

	template <unsigned CELLSIZE>
	inline ahash_result<CELLSIZE> fuzzy_ahash(const cv::Mat& img, uchar threshold=0, unsigned mode=ahash_result<CELLSIZE>::ALL)
	{
		// return 9 uint64_ts, each representing a 5x5 section of the 7x7 img, an 8x8 section of an 10x10 img, etc
		cv::Mat gray = img;
		if (img.channels() != 1)
			cv::cvtColor(gray, gray, cv::COLOR_RGB2GRAY);

		if (threshold == 0)
			threshold = Cell(gray).mean_grayscale();

		intx::uint128 res(0);
		int bitpos = gray.cols*gray.rows - 1; // 8*8 - 1
		for (int i = 0; i < gray.rows; ++i)
		{
			const uchar* p = gray.ptr<uchar>(i);
			for (int j = 0; j < gray.cols; ++j, --bitpos)
				res |= intx::uint128(p[j] > threshold) << bitpos;
		}
		return ahash_result<CELLSIZE>(res, mode);
	}

	template <unsigned CELLSIZE>
	CIMBAR_ALWAYS_INLINE inline ahash_result<CELLSIZE> fuzzy_ahash(const bitmatrix& img, unsigned mode=ahash_result<CELLSIZE>::ALL)
	{
		constexpr unsigned readlen = CELLSIZE + 2;
		constexpr uint64_t rowMask = (1ULL << CELLSIZE) - 1ULL;
		constexpr uint64_t fullMask = (CELLSIZE * CELLSIZE >= 64) ? ~0ULL : ((1ULL << (CELLSIZE * CELLSIZE)) - 1ULL);

		std::array<uint16_t, readlen> rows;
		for (unsigned i = 0; i < readlen; ++i)
			rows[i] = static_cast<uint16_t>(img.get(0, i, readlen));

		auto packCol = [&](unsigned shift, unsigned dy) -> uint64_t {
			uint64_t h = 0;
			for (unsigned k = 0; k < CELLSIZE; ++k)
				h = (h << CELLSIZE) | ((static_cast<uint64_t>(rows[dy + k]) >> shift) & rowMask);
			return h;
		};

		uint64_t h1 = packCol(1, 0);
		uint64_t h4 = ((h1 << CELLSIZE) | ((static_cast<uint64_t>(rows[CELLSIZE]) >> 1) & rowMask)) & fullMask;
		uint64_t h7 = ((h4 << CELLSIZE) | ((static_cast<uint64_t>(rows[CELLSIZE + 1]) >> 1) & rowMask)) & fullMask;

		if (mode == ahash_result<CELLSIZE>::ALL)
		{
			uint64_t h0 = packCol(2, 0);
			uint64_t h3 = ((h0 << CELLSIZE) | ((static_cast<uint64_t>(rows[CELLSIZE]) >> 2) & rowMask)) & fullMask;
			uint64_t h6 = ((h3 << CELLSIZE) | ((static_cast<uint64_t>(rows[CELLSIZE + 1]) >> 2) & rowMask)) & fullMask;

			uint64_t h2 = packCol(0, 0);
			uint64_t h5 = ((h2 << CELLSIZE) | (static_cast<uint64_t>(rows[CELLSIZE]) & rowMask)) & fullMask;
			uint64_t h8 = ((h5 << CELLSIZE) | (static_cast<uint64_t>(rows[CELLSIZE + 1]) & rowMask)) & fullMask;

			return ahash_result<CELLSIZE>(std::array<uint64_t, 9>{h0, h1, h2, h3, h4, h5, h6, h7, h8}, mode);
		}

		uint64_t h3 = packCol(2, 1);
		uint64_t h5 = packCol(0, 1);
		return ahash_result<CELLSIZE>(std::array<uint64_t, 9>{0, h1, 0, h3, h4, h5, 0, h7, 0}, mode);
	}
}
