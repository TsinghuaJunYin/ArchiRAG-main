from PIL import Image, ImageDraw, ImageFont
import math


def concat_images_with_bbox(images, bboxs=None, arrangement=(3,3), scale=1.0, line_width=40,max_pixel=None, labels=None):
    if not images:
        raise ValueError("At least one image is required to build a montage")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a finite positive number")
    if max_pixel is not None and (type(max_pixel) is not int or max_pixel < 1):
        raise ValueError("max_pixel must be a positive integer pixel budget")

    rgb_images = []
    for image in images:
        if isinstance(image, Image.Image):
            rgb_images.append(image if image.mode == 'RGB' else image.convert('RGB'))
        else:
            with Image.open(image) as opened:
                rgb_images.append(opened.convert('RGB'))
    images = rgb_images
    width, height = max(images, key=lambda image: image.width * image.height).size
    if type(line_width) is not int or line_width < 0:
        raise ValueError("line_width must be a non-negative integer")

    if isinstance(arrangement, tuple) and len(arrangement) == 2:
        rows, columns = arrangement
    elif arrangement == 'horizontal':
        rows, columns = 1, len(images)
    elif arrangement == 'vertical':
        rows, columns = len(images), 1
    else:
        raise ValueError("arrangement must be a positive (rows, columns) tuple, 'horizontal', or 'vertical'")
    if type(rows) is not int or type(columns) is not int or rows < 1 or columns < 1:
        raise ValueError("Montage rows and columns must both be positive integers")

    total_cells = rows * columns
    if len(images) > total_cells:
        raise ValueError(f"Montage has {total_cells} cells for {len(images)} images; refusing to drop pages")
    if max_pixel is not None and max_pixel < total_cells:
        raise ValueError("max_pixel must be at least the number of montage cells")

    if max_pixel is not None:
        predicted_width = columns * width + (columns - 1) * line_width
        predicted_height = rows * height + (rows - 1) * line_width
        if predicted_width * predicted_height > max_pixel:
            original_width, original_height, original_line_width = width, height, line_width
            pre_scale = (max_pixel / (predicted_width * predicted_height)) ** 0.5
            width = max(1, int(width * pre_scale))
            height = max(1, int(height * pre_scale))
            line_width = 0 if line_width == 0 else max(1, int(line_width * pre_scale))

            def montage_dimensions():
                return (
                    columns * width + (columns - 1) * line_width,
                    rows * height + (rows - 1) * line_width,
                )

            predicted_width, predicted_height = montage_dimensions()
            while predicted_width * predicted_height > max_pixel:
                candidates = []
                if width > 1:
                    candidates.append((width / original_width, "width"))
                if height > 1:
                    candidates.append((height / original_height, "height"))
                if line_width > 0:
                    candidates.append((line_width / original_line_width, "line_width"))
                if not candidates:
                    raise ValueError("max_pixel is too small for the requested montage arrangement")
                _, dimension = max(candidates)
                if dimension == "width":
                    width -= 1
                elif dimension == "height":
                    height -= 1
                else:
                    line_width -= 1
                predicted_width, predicted_height = montage_dimensions()

    if bboxs is not None and len(bboxs) != len(images):
        raise ValueError("bboxs must contain one list of boxes per input image")
    if labels is not None and len(labels) != len(images):
        raise ValueError("labels must contain one label per input image")

    label_height = min(height // 3, max(18, round(height * 0.08))) if labels is not None else 0
    font_size = max(1, min(round(label_height * 0.78), width // 3))
    label_font = ImageFont.load_default(size=font_size) if label_height else None
    images_resized = []
    transforms = []
    for image in images:
        body_height = height - label_height
        ratio = min(width / image.width, body_height / image.height)
        fitted_width = max(1, min(width, round(image.width * ratio)))
        fitted_height = max(1, min(body_height, round(image.height * ratio)))
        offset_x = (width - fitted_width) // 2
        offset_y = label_height + (body_height - fitted_height) // 2
        tile = Image.new('RGB', (width, height), color=(255, 255, 255))
        tile.paste(image.resize((fitted_width, fitted_height), Image.Resampling.LANCZOS), (offset_x, offset_y))
        images_resized.append(tile)
        transforms.append((offset_x, offset_y, fitted_width, fitted_height))
    if len(images_resized) < total_cells:
        blank_img = Image.new('RGB', (width, height), color=(255, 255, 255))
        images_resized.extend([blank_img] * (total_cells - len(images_resized)))

    total_width = columns * width + (columns - 1) * line_width
    total_height = rows * height + (rows - 1) * line_width
    new_img = Image.new('RGB', (total_width, total_height), color=(0,0,0))  
    draw = ImageDraw.Draw(new_img)


    for idx, img in enumerate(images_resized):
        row = idx // columns
        col = idx % columns
        x = col * (width + line_width)
        y = row * (height + line_width)
        new_img.paste(img, (x, y))
        if label_font is not None and idx < len(labels):
            draw.rectangle((x, y, x + width - 1, y + label_height - 1), fill=(24, 24, 24))
            draw.text((x + width // 2, y + label_height // 2), str(labels[idx]),
                      font=label_font, anchor="mm", fill=(255, 255, 255))
        if bboxs is not None and idx < len(bboxs):
            offset_x, offset_y, fitted_width, fitted_height = transforms[idx]
            for box in bboxs[idx] or []:
                if len(box) != 4:
                    raise ValueError("Each bounding box must be [y_min, x_min, y_max, x_max]")
                y0, x0, y1, x1 = [float(value) for value in box]
                if not (0 <= y0 < y1 <= 1 and 0 <= x0 < x1 <= 1):
                    raise ValueError("Bounding-box coordinates must satisfy 0 <= min < max <= 1")
                draw.rectangle(
                    (x + offset_x + round(x0 * fitted_width), y + offset_y + round(y0 * fitted_height),
                     x + offset_x + round(x1 * fitted_width), y + offset_y + round(y1 * fitted_height)),
                    outline=(255, 0, 0),
                    width=max(2, line_width // 8),
                )


    output_scale = float(scale)
    if max_pixel is not None:
        total_pixels = total_width * total_height
        if total_pixels > max_pixel:
            output_scale = min(output_scale, (max_pixel / total_pixels) ** 0.5)
    scaled_width = max(1, round(total_width * output_scale))
    scaled_height = max(1, round(total_height * output_scale))
    if max_pixel is not None:
        while scaled_width * scaled_height > max_pixel:
            width_scale = scaled_width / total_width
            height_scale = scaled_height / total_height
            if scaled_width > 1 and (width_scale >= height_scale or scaled_height == 1):
                scaled_width -= 1
            elif scaled_height > 1:
                scaled_height -= 1
            else:
                break
    final_img = new_img if (scaled_width, scaled_height) == new_img.size else new_img.resize((scaled_width, scaled_height))

    if bboxs is None:
        return final_img

    mapped_boxes = []
    for idx, page_boxes in enumerate(bboxs):
        row, col = divmod(idx, columns)
        origin_x = col * (width + line_width)
        origin_y = row * (height + line_width)
        offset_x, offset_y, fitted_width, fitted_height = transforms[idx]
        page_mapped = []
        for y0, x0, y1, x1 in page_boxes or []:
            page_mapped.append([
                (origin_y + offset_y + float(y0) * fitted_height) / total_height,
                (origin_x + offset_x + float(x0) * fitted_width) / total_width,
                (origin_y + offset_y + float(y1) * fitted_height) / total_height,
                (origin_x + offset_x + float(x1) * fitted_width) / total_width,
            ])
        mapped_boxes.append(page_mapped)
    return final_img, mapped_boxes
