#pragma once
// Graphics backend that draws nothing, so the game's draw chain can run headless.
// The game keeps running its draw callbacks (some advance ANM state), only the API calls are dropped.

#include "../graphics/GfxInterface.hpp"

struct NullGfx : GfxInterface
{
    u32 nextTexture = 1;
    i32 viewport[4] = {0, 0, 640, 480};
    f32 depthRange[2] = {0.0f, 1.0f};

    void SetFogRange(f32, f32) override {}
    void SetFogColor(ZunColor) override {}
    void ToggleVertexAttribute(u8, bool) override {}
    void SetAttributePointer(VertexAttributeArrays, std::size_t, void *) override {}
    void SetColorOp(TextureOpComponent, ColorOp) override {}
    void SetTextureFactor(ZunColor) override {}
    void SetTransformMatrix(TransformMatrix, const ZunMatrix &) override {}
    void SetTextureFilter() override {}
    void GetViewport(u32 *out) override
    {
        for (int i = 0; i < 4; i++)
            out[i] = (u32)viewport[i];
    }
    void GetDepthRange(f32 *out) override
    {
        out[0] = depthRange[0];
        out[1] = depthRange[1];
    }
    void SetViewport(i32 x, i32 y, i32 width, i32 height) override
    {
        viewport[0] = x;
        viewport[1] = y;
        viewport[2] = width;
        viewport[3] = height;
    }
    void SetDepthRange(f32 nearPlane, f32 farPlane) override
    {
        depthRange[0] = nearPlane;
        depthRange[1] = farPlane;
    }
    void Enable(Capabilities) override {}
    bool HasError() override
    {
        return false;
    }
    void SetBlendMode(BlendMode) override {}
    void SetDepthMask(bool) override {}
    void SetDepthFunc(DepthFunc) override {}
    void SetClearDepth(f32) override {}
    void SetClearColor(f32, f32, f32, f32) override {}
    void Clear(u32) override {}
    GfxTextureHandle CreateTexture() override
    {
        return GfxTextureHandle(nextTexture++);
    }
    void BindTexture(GfxTextureHandle) override {}
    void DeleteTexture(GfxTextureHandle) override {}
    void SetTextureImage(u32, u32, PixelFormat, PixelDataType, const void *) override {}
    void SetTextureSubImage(i32, i32, i32, i32, const void *) override {}
    void ReadPixels(i32, i32, i32, i32, const void *) override {}
    void Draw(PrimitiveType, i32, i32) override {}
    void SwapBuffers() override {}
};
