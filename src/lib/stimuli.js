import abstractImage from '../assets/images/abstract.jpg'
import cartoonNatureImage from '../assets/images/cartoonnature.jpg'
import portraitImage from '../assets/images/portrait.jpg'

export const IMAGE_DISPLAY_DURATION_MS = 10_000

export const ASSESSMENT_IMAGES = [
  { src: abstractImage, name: 'Abstract Art' },
  { src: cartoonNatureImage, name: 'Cartoon Nature' },
  { src: portraitImage, name: 'Portrait' },
]

export const ASSESSMENT_DURATION_MS =
  ASSESSMENT_IMAGES.length * IMAGE_DISPLAY_DURATION_MS

/** Which image to show at a given time into the capture. */
export const imageIndexAt = (elapsedMs) =>
  Math.min(
    ASSESSMENT_IMAGES.length - 1,
    Math.floor(elapsedMs / IMAGE_DISPLAY_DURATION_MS)
  )
