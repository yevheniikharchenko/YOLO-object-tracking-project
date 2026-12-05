from random import randint

class ColorPairGenerator:
    def __init__(self):
        pass

    @classmethod
    def get_color_luminance(cls, color : tuple) -> float:
        rgb = []
        for component in color:
            c_norm = component / 255.
            if c_norm < 0.03928:
                c_norm /= 12.92
            else:
                c_norm = ((c_norm + 0.055) / 1.055) ** 2.4
            rgb.append(c_norm)
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    @classmethod
    def generate_random_color(cls) -> tuple:
        return randint(0, 255), randint(0, 255), randint(0, 255)

    @classmethod
    def get_contrast_ratio(cls, lum1 : float, lum2 : float) -> float:
        lum_max = max(lum1, lum2)
        lum_min = min(lum1, lum2)
        return (lum_max + .05) / (lum_min + .05)

    @classmethod
    def get_readable_pair(cls) -> tuple:
        bg_color = cls.generate_random_color()
        bg_luminance = cls.get_color_luminance(bg_color)

        white_luminance = 1.
        black_luminance = 0.

        contrast_with_white = cls.get_contrast_ratio(bg_luminance, white_luminance)
        contrast_with_black = cls.get_contrast_ratio(bg_luminance, black_luminance)

        if contrast_with_white >= contrast_with_black:
            text_color = (255, 255, 255)
        else:
            text_color = (0, 0, 0)

        return bg_color, text_color

def main():
    pass

if __name__ == '__main__':
    main()