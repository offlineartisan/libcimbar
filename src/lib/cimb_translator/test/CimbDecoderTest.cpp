/* This code is subject to the terms of the Mozilla Public License, v.2.0. http://mozilla.org/MPL/2.0/. */
#include "unittest.h"
#include "TestHelpers.h"

#include "CimbDecoder.h"

#include "bit_file/bitbuffer.h"
#include "bit_file/bitmatrix.h"
#include "cimb_translator/Common.h"
#include "serialize/format.h"
#include <opencv2/opencv.hpp>

#include <iostream>
#include <string>
#include <vector>
using std::string;

namespace {
	// for performance reasons, the high level Decoder/CimbReader does the decode in 2 parts. This is the one-shot version.
	unsigned decode(CimbDecoder& cd, const cv::Mat& tile10)
	{
		unsigned drift_offset;
		unsigned distance;
		unsigned bits = cd.decode_symbol(tile10, drift_offset, distance);

		auto [x,y] = CellDrift::driftPairs[drift_offset];
		cv::Rect crop(1+x, 1+y, tile10.cols-2, tile10.rows-2);
		cv::Mat tile8 = tile10(crop);

		bits |= cd.decode_color(tile8, 1) << cd.symbol_bits();
		return bits;
	}
}

TEST_CASE( "CimbDecoderTest/testSimpleDecode", "[unit]" )
{
	CimbDecoder cd(4, 0);

	for (unsigned i = 0; i < 16; ++i)
	{
		cv::Mat tile = cimbar::getTile(4, i, true);
		cv::Mat tenxten(10, 10, tile.type());
		tile.copyTo(tenxten(cv::Rect(cv::Point(1, 1), tile.size())));
		unsigned res = decode(cd, tenxten);
		assertEquals(i, res);
	}
}

TEST_CASE( "CimbDecoderTest/testPrethresholdDecode", "[unit]" )
{
	// validate the bitmatrix version acts as we expect
	CimbDecoder cd(4, 0, true, 0xFF);

	for (unsigned i = 0; i < 16; ++i)
	{
		cv::Mat tile = cimbar::getTile(4, i, true);
		cv::Mat tenxten(10, 10, tile.type(), cv::Scalar(0, 0, 0));
		tile.copyTo(tenxten(cv::Rect(cv::Point(1, 1), tile.size())));

		// grayscale and threshold, since that's what average_hash needs
		cv::cvtColor(tenxten, tenxten, cv::COLOR_RGB2GRAY);
		cv::adaptiveThreshold(tenxten, tenxten, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 9, 0);

		bitbuffer bb((100/8) + 1);
		bitmatrix::mat_to_bitbuffer(tenxten, bb.get_writer());
		bitmatrix bm(bb, 10, 10);

		unsigned drift_offset;
		unsigned distance;
		unsigned res = cd.decode_symbol(bm, drift_offset, distance);
		assertEquals(i, res);
		assertEquals(4, drift_offset);
		assertEquals(0, distance);
	}
}

TEST_CASE( "CimbDecoderTest/test_get_best_color_mode0", "[unit]" )
{
	CimbDecoder cd(4, 2);

	// obvious ones
	assertEquals(2, cd.get_best_color(255, 0, 255, 0));
	assertEquals(1, cd.get_best_color(255, 255, 0, 0));
	assertEquals(0, cd.get_best_color(0, 255, 255, 0));
	assertEquals(3, cd.get_best_color(0, 255, 0, 0));

	// arbitrary edge cases. We can't really say anything about the value of these colors, but we can at least pick a consistent one
	assertEquals(0, cd.get_best_color(0, 0, 0, 0));
	assertEquals(0, cd.get_best_color(70, 70, 70, 0));

	// these we can use!
	assertEquals(3, cd.get_best_color(20, 200, 20, 0));
	assertEquals(3, cd.get_best_color(50, 155, 50, 0));

	assertEquals(2, cd.get_best_color(200, 30, 200, 0));
	assertEquals(2, cd.get_best_color(155, 50, 155, 0));

	assertEquals(1, cd.get_best_color(200, 155, 20, 0));
	assertEquals(1, cd.get_best_color(155, 155, 50, 0));

	assertEquals(0, cd.get_best_color(50, 155, 200, 0));
	assertEquals(0, cd.get_best_color(50, 155, 155, 0));
}

TEST_CASE( "CimbDecoderTest/test_get_best_color_mode1", "[unit]" )
{
	CimbDecoder cd(4, 2);

	// obvious ones
	assertEquals(3, cd.get_best_color(255, 0, 255, 1));
	assertEquals(2, cd.get_best_color(255, 255, 0, 1));
	assertEquals(1, cd.get_best_color(0, 255, 255, 1));
	assertEquals(0, cd.get_best_color(0, 255, 0, 1));

	// arbitrary edge cases. We can't really say anything about the value of these colors, but we can at least pick a consistent one
	assertEquals(0, cd.get_best_color(0, 0, 0, 1));
	assertEquals(0, cd.get_best_color(70, 70, 70, 1));

	// these we can use!
	assertEquals(0, cd.get_best_color(20, 200, 20, 1));
	assertEquals(0, cd.get_best_color(50, 155, 50, 1));

	assertEquals(3, cd.get_best_color(200, 30, 200, 1));
	assertEquals(3, cd.get_best_color(155, 50, 155, 1));

	assertEquals(2, cd.get_best_color(200, 155, 20, 1));
	assertEquals(2, cd.get_best_color(155, 155, 50, 1));

	assertEquals(1, cd.get_best_color(50, 155, 200, 1));
	assertEquals(1, cd.get_best_color(50, 155, 155, 1));
}

TEST_CASE( "CimbDecoderTest/testColorDecode", "[unit]" )
{
	CimbDecoder cd(4, 2);

	cv::Mat tile = cimbar::getTile(4, 2, true, 4, 2);
	cv::resize(tile, tile, cv::Size(10, 10));

	unsigned color = cd.decode_color(Cell(tile), 1);
	assertEquals(2, color);
	unsigned res = decode(cd, tile);
	assertEquals(34, res);
}

TEST_CASE( "CimbDecoderTest/testAllColorDecodes", "[unit]" )
{
	CimbDecoder cd(4, 2);

	for (unsigned c = 0; c < 4; ++c)  // 2 color bits == 4 colors
		for (unsigned i = 0; i < 16; ++i)
		{
			DYNAMIC_SECTION( "testColor " << c << ":" << i )
			{
				cv::Mat tile = cimbar::getTile(4, i, true, 4, c);
				cv::Mat tenxten(10, 10, tile.type(), {0,0,0});
				tile.copyTo(tenxten(cv::Rect(cv::Point(1, 1), tile.size())));

				unsigned color = cd.decode_color(Cell(tenxten), 1);
				assertEquals(c, color);
				unsigned res = decode(cd, tenxten);
				assertEquals(i+16*c, res);
			}
		}
}

TEST_CASE( "CimbDecoderTest/test_decode_symbol_sloppy", "[unit]" )
{
	CimbDecoder cd(4, 2);

	cv::Mat cell = TestCimbar::loadSample("mycell.png");

	unsigned drift_offset;
	unsigned best_distance;
	unsigned res = cd.decode_symbol(cell, drift_offset, best_distance);
	assertEquals(0, res);
	assertEquals(7, drift_offset);
	assertEquals(6, best_distance);
}

TEST_CASE( "CimbDecoderTest/testPrethresholdDecode.DriftsAndCooldown", "[unit]" )
{
	CimbDecoder cd(4, 0, true, 0xFF);
	const unsigned sym = 11;
	cv::Mat tile = cimbar::getTile(4, sym, true);
	uint64_t expectedHash = image_hash::average_hash(tile);

	// Build exact 8x8 binary tile matching expectedHash so adaptiveThreshold border replication cannot flip corner bits
	cv::Mat binTile(8, 8, CV_8UC1, cv::Scalar(0));
	for (int r = 0; r < 8; ++r)
		for (int c = 0; c < 8; ++c)
		{
			unsigned bitPos = 63u - static_cast<unsigned>(r * 8 + c);
			binTile.at<uchar>(r, c) = ((expectedHash >> bitPos) & 1ULL) ? 255 : 0;
		}

	for (unsigned drift = 0; drift < 9; ++drift)
	{
		auto [dx, dy] = CellDrift::driftPairs[drift];
		// Use a 16x16 canvas (pixel count multiple of 8) with non-zero bitmatrix origin
		cv::Mat canvas(16, 16, CV_8UC1, cv::Scalar(0));
		binTile.copyTo(canvas(cv::Rect(cv::Point(4 + dx, 4 + dy), binTile.size())));

		bitbuffer bb(16 * 16 / 8);
		bitmatrix::mat_to_bitbuffer(canvas, bb.get_writer());
		bitmatrix bm(bb, 16, 16, 3, 3);

		bool isCorner = (drift == 0 || drift == 2 || drift == 6 || drift == 8);
		unsigned cooldown = isCorner ? 0xFE : 0xFF;
		unsigned drift_offset = 99;
		unsigned distance = 99;
		unsigned res = cd.decode_symbol(bm, drift_offset, distance, cooldown);
		assertEquals( sym, res );
		assertEquals( drift, drift_offset );
		assertEquals( 0U, distance );

		// Center must never be skipped even when cooldown == 4
		if (drift == 4)
		{
			res = cd.decode_symbol(bm, drift_offset, distance, 4);
			assertEquals( sym, res );
			assertEquals( 4U, drift_offset );
			assertEquals( 0U, distance );
		}
		else if (!isCorner)
		{
			// Blocking a side drift via cooldown must prevent selecting that drift
			unsigned skipped_drift = 99;
			unsigned skipped_dist = 99;
			cd.decode_symbol(bm, skipped_drift, skipped_dist, drift);
			assertTrue( skipped_drift != drift );
			assertTrue( skipped_dist > 0 );
		}
		else
		{
			// Without cooldown == 0xFE (FAST mode), corners are not searched
			unsigned fast_drift = 99;
			unsigned fast_dist = 99;
			cd.decode_symbol(bm, fast_drift, fast_dist, 0xFF);
			assertTrue( fast_drift != drift );
			assertTrue( fast_dist > 0 );
		}
	}
}

TEST_CASE( "CimbDecoderTest/test_get_best_color_squared_metric", "[unit]" )
{
	// Exercises squared (L2) vs linear (L1) relative color difference on 8-color palette:
	// fixed=(255,0,136) has L2(idx 7)=27762 < L2(idx 6)=28322, whereas L1(idx 6)=238 < L1(idx 7)=272.
	CimbDecoder cd8(4, 3);
	assertEquals( 7U, cd8.get_best_color(45, 0, 24, 1) );
}
