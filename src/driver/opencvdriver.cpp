/*
     Copyright 2024 Felix Weinmann

     Licensed under the Apache License, Version 2.0 (the "License");
     you may not use this file except in compliance with the License.
     You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

     Unless required by applicable law or agreed to in writing, software
     distributed under the License is distributed on an "AS IS" BASIS,
     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
     See the License for the specific language governing permissions and
     limitations under the License.
 */
#include "opencvdriver.h"
#include "driver/cameradriver.h"
#include "log.h"
#include <ctime>
#include <linux/videodev2.h>
#include <opencv2/videoio.hpp>

// CAP_PROP_AUTO_EXPOSURE on backends other than V4L2: an OpenCV convention no header defines.
static constexpr double OPENCV_AUTO_EXPOSURE_ON = 0.75;
static constexpr double OPENCV_AUTO_EXPOSURE_OFF = 0.25;

OpenCVDriver::OpenCVDriver(const CameraConfig& config): capture(config.device, cv::CAP_ANY, {cv::CAP_PROP_HW_ACCELERATION, cv::VIDEO_ACCELERATION_ANY}), name(config.device), pixelFormat(config.pixelFormat), fps(config.fps), bufferCount(config.bufferCount) {
	std::replace(name.begin(), name.end(), '/', '_');

	// Usually a wrong path or a camera busy in another program; later calls would throw.
	if(!capture.isOpened())
		FATAL("Could not open camera " << config.device << ": no OpenCV backend can open it. Check the path, and whether another program is using the camera (fuser -v " << config.device << ").");

	// The default is a compressed data stream to unlock the highest resolution - framerate combination on USB2 cameras.
	// USB3 cameras can offer the same modes uncompressed, which avoids the slow JPEG decoding.
	capture.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc(pixelFormat[0], pixelFormat[1], pixelFormat[2], pixelFormat[3]));
}

// The V4L2 backend passes values unconverted to the camera controls
bool OpenCVDriver::isV4L2() const {
	return (int)capture.get(cv::CAP_PROP_BACKEND) == cv::CAP_V4L2;
}

std::shared_ptr<RawImage> OpenCVDriver::readImage() {
	if(image == nullptr || !image.unique())
		image = std::make_shared<RawImage>(&PixelFormat::BGR8, capture.get(cv::CAP_PROP_FRAME_WIDTH), capture.get(cv::CAP_PROP_FRAME_HEIGHT), name);

	CLMap<uint8_t> map = image->write<uint8_t>();
	cv::Mat mat(cv::Size(image->width, image->height), CV_8UC3, (void*)*map);
	if(!capture.read(mat))
		return nullptr;

	// V4L2 streams start on the first read; some UVC cameras ignore exposure set before that.
	if(!exposureApplied) {
		applyExposure();
		exposureApplied = true;
	}

	return image;
}

const PixelFormat OpenCVDriver::format() {
	return PixelFormat::BGR8;
}

double OpenCVDriver::expectedFrametime() {
	double fps = capture.get(cv::CAP_PROP_FPS);

	if(fps == 0.0) // Unavailable for cameras, estimate 30 FPS
		fps = 30.0;

	return 1 / fps;
}


double OpenCVDriver::getTime() {
	double pos = capture.get(cv::CAP_PROP_POS_FRAMES);

	if(pos == -1) // Not a video file, use real time
		return getRealTime();

	return pos / capture.get(cv::CAP_PROP_FPS);
}

double OpenCVDriver::getCaptureTime() {
	const double now = getTime();

	if(!isV4L2())
		return now;

	// V4L2 stamps each buffer with CLOCK_MONOTONIC when the driver receives the start of the frame. Transfer, queueing
	// and JPEG decoding happen after that, so convert the age of the buffer to the clock used by getTime().
	timespec monotonic{};
	clock_gettime(CLOCK_MONOTONIC, &monotonic);
	const double age = (double)monotonic.tv_sec + (double)monotonic.tv_nsec / 1e9 - capture.get(cv::CAP_PROP_POS_MSEC) / 1000.0;

	// Drivers using another clock or no timestamps at all result in implausible ages
	if(age < 0.0 || age > 1.0)
		return now;

	return now - age;
}

uint32_t OpenCVDriver::getWidth() {
    return (uint32_t)capture.get(cv::CAP_PROP_FRAME_WIDTH);
}

uint32_t OpenCVDriver::getHeight() {
    return (uint32_t)capture.get(cv::CAP_PROP_FRAME_HEIGHT);
}

void OpenCVDriver::setResolution(uint32_t width, uint32_t height) {
	if(width == 0 || height == 0) {
		width = INT_MAX;
		height = INT_MAX;
	}

	capture.set(cv::CAP_PROP_FRAME_WIDTH, width);
	capture.set(cv::CAP_PROP_FRAME_HEIGHT, height);

	// The available frame rates depend on pixel format and resolution
	if(fps > 0.0)
		capture.set(cv::CAP_PROP_FPS, fps);

	// When processing is slower than the camera, every queued buffer fills up and each read returns the oldest frame,
	// so the detection lags by the whole queue. Fewer buffers make the camera drop frames instead of delaying them.
	if(bufferCount > 0)
		capture.set(cv::CAP_PROP_BUFFERSIZE, bufferCount);

	if(isV4L2()) {
		const int actual = (int)capture.get(cv::CAP_PROP_FOURCC);
		const std::string actualFourcc {(char)(actual & 0xff), (char)((actual >> 8) & 0xff), (char)((actual >> 16) & 0xff), (char)((actual >> 24) & 0xff)};
		VP_LOG("Camera mode: " << getWidth() << "x" << getHeight() << " " << actualFourcc << " " << capture.get(cv::CAP_PROP_FPS) << " fps");
		if(actualFourcc != pixelFormat)
			WARN("Camera does not support pixel_format " << pixelFormat);
	}
}

float OpenCVDriver::getExposure() {
	// V4L2 exposure unit is 100 µs
	return (float)capture.get(cv::CAP_PROP_EXPOSURE) / (isV4L2() ? 10.0f : 1000.0f);
}

void OpenCVDriver::setExposure(float exposure) {
	this->exposure = exposure;
	applyExposure();
}

void OpenCVDriver::applyExposure() {
	const bool v4l2 = isV4L2();
	double autoMode = OPENCV_AUTO_EXPOSURE_ON;
	double manualMode = OPENCV_AUTO_EXPOSURE_OFF;

	// V4L2 passes the value straight to V4L2_CID_EXPOSURE_AUTO; UVC cameras offer manual and aperture
	// priority (automatic).
	if(v4l2) {
		autoMode = V4L2_EXPOSURE_APERTURE_PRIORITY;
		manualMode = V4L2_EXPOSURE_MANUAL;
	}

	if(!capture.set(cv::CAP_PROP_AUTO_EXPOSURE, autoMode) && v4l2)
		capture.set(cv::CAP_PROP_AUTO_EXPOSURE, V4L2_EXPOSURE_AUTO); // For cameras without aperture priority mode
	if(exposure == 0.0f)
		return;

	// Passing through automatic first: some UVC cameras (e.g. the SunplusIT UC70) keep their last
	// exposure and ignore exposure_time_absolute until they switch from automatic to manual.
	capture.set(cv::CAP_PROP_AUTO_EXPOSURE, manualMode);
	// V4L2 exposure unit is 100 µs
	capture.set(cv::CAP_PROP_EXPOSURE, exposure * (v4l2 ? 10.0 : 1000.0));
}

float OpenCVDriver::getGain() {
    return (float)capture.get(cv::CAP_PROP_GAIN);
}

void OpenCVDriver::setGain(float gain) {
	if(gain == 0.0f) {
		if(isV4L2()) // No automatic gain value, -1 would be sent to the camera as is
			return;

		gain = -1.0f;
	}

	capture.set(cv::CAP_PROP_GAIN, gain);
}

float OpenCVDriver::getGamma() {
	return (float)capture.get(cv::CAP_PROP_GAMMA) / (isV4L2() ? 100.0f : 1.0f);
}

void OpenCVDriver::setGamma(float gamma) {
	if(isV4L2()) {
		// V4L2 has no gamma switch: send 1.0 (no gamma) explicitly, UVC unit is gamma * 100
		capture.set(cv::CAP_PROP_GAMMA, gamma * 100.0);
	} else if(gamma != 1.0f) {
		capture.set(cv::CAP_PROP_GAMMA, gamma);
	}
}

WhiteBalanceType OpenCVDriver::getWhiteBalanceType() {
	if(capture.get(cv::CAP_PROP_AUTO_WB) == 1.0) {
		return WhiteBalanceType::WhiteBalanceType_AutoOutdoor;
	} else {
    	return WhiteBalanceType::WhiteBalanceType_Manual;
	}
}

float OpenCVDriver::getWhiteBalanceBlue() {
    return (float)capture.get(cv::CAP_PROP_WHITE_BALANCE_BLUE_U);
}

float OpenCVDriver::getWhiteBalanceRed() {
    return (float)capture.get(cv::CAP_PROP_WHITE_BALANCE_RED_V);
}

void OpenCVDriver::setWhiteBalance(WhiteBalanceType type, float blue, float red) {
	if(type != WhiteBalanceType::WhiteBalanceType_Manual) {
		capture.set(cv::CAP_PROP_AUTO_WB, 1.0);
	} else {
		capture.set(cv::CAP_PROP_AUTO_WB, 0.0);
		capture.set(cv::CAP_PROP_WHITE_BALANCE_BLUE_U, blue);
		capture.set(cv::CAP_PROP_WHITE_BALANCE_RED_V, red);
	}
}
